"""The two sticker centres against photogrammetry (``cloudet photogrammetry <project> compare-centres``).

Every exported sticker observation has two silver-dot points: the rim fit's
(``xyz``, the one the registration uses) and Detect's independent centre
(``xyz_detect``, see :mod:`cloudet.registration.markers`). Photogrammetry
measures the same point, so it decides which centre is right. For the
observations of matched stickers that have both points, each method's
difference from the photogrammetry point is split into the part along the
sticker's normal and the part in its face, two ways:

* **per scan** (independent of the registration): in each scan, the
  photogrammetry points fitted rigidly (scale fixed to the matching's) to
  that scan's sticker points; with 4+ stickers each point's residual is
  left out of its own fit. It shows errors that vary from sticker to
  sticker; a shift common to a scan's stickers is absorbed.
* **common frame**: the sticker points moved by the cones + edges
  registration (adjusted here without stickers and photogrammetry, so it
  favours neither method), the photogrammetry fitted to them by one
  similarity per method. It also shows a shift common to a scan (its mean
  residual), within that registration's pose 1σ.

Read only; nothing is saved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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

    def to_json(self) -> dict:
        return {"scale": self.scale, "per_scan": self.per_scan, "common": self.common,
                "common_scans": self.common_scans, "left_out": self.left_out, "rows": self.rows}


def _split(r: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    rn = float(r @ n)
    return rn, float(np.linalg.norm(r - rn * n))


def _rms(v) -> float | None:
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.mean(v ** 2))) * 1e3 if len(v) else None


def _cones_edges(root: Path, params, markers):
    """Transforms and per-scan pose 1σ (µm) of the adjustment from cones and
    accepted edges only."""
    from cloudet.registration.adjust import adjust
    from cloudet.registration.markers import MarkerSet
    from cloudet.registration.run import accepted_edges, held_classes, load_edges
    from cloudet.registration.scans import load_scans

    scans = load_scans(root)
    edges = load_edges(root, scans)
    use, _status = accepted_edges(edges, params)
    cones = MarkerSet([o for o in markers.observations if o.kind != "sticker"], sigma_mm=markers.sigma_mm)
    a = adjust(scans, cones, use, centers=(edges.centers if edges else None) or None,
               variance_components=params.variance_components, fixed_variance=held_classes(params))
    return a.transforms, {s: d.translation_std_max_mm * 1e3 for s, d in a.scans.items()}


def compare_centres(root: str | Path, params=None) -> CentreComparison:
    """See the module docstring. Needs ``photogrammetry.json`` and its
    matches, and markers.json written with Detect's centres."""
    from cloudet.project.store import load_settings
    from cloudet.registration.markers import load_markers
    from cloudet.registration.photogrammetry import fit_similarity, load_matches, load_photogrammetry

    root = Path(root)
    params = params or load_settings(root).registration
    markers = load_markers(root)
    points, matches = load_photogrammetry(root), load_matches(root)
    if markers is None:
        raise FileNotFoundError(f"no markers.json in {root}")
    if points is None or matches is None:
        raise FileNotFoundError("no photogrammetry points or matches (cloudet photogrammetry import / match first)")
    photo_of = {}
    for p in matches.used_pairs():
        pt = points.get(p.photo)
        if pt is not None and pt.use:
            photo_of[p.marker] = np.asarray(pt.xyz, dtype=np.float64)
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

    def pts(oo, method):
        return np.array([o.xyz if method == "rim" else o.xyz_detect for o in oo], dtype=np.float64)

    # per scan: rigid, scale fixed, leave one out with 4+
    for sid in dict.fromkeys(o.scan for o in obs):
        oo = [o for o in obs if o.scan == sid]
        if len(oo) < 3:
            out.left_out.append(f"{sid}: {len(oo)} matched sticker(s), a scan needs 3 for its own fit")
            continue
        P = out.scale * np.array([photo_of[o.marker] for o in oo])
        loo = len(oo) >= 4
        res = {}
        try:
            for m in METHODS:
                X = pts(oo, m)
                r = np.zeros_like(X)
                for k in range(len(oo)):
                    keep = [i for i in range(len(oo)) if i != k] if loo else list(range(len(oo)))
                    S = fit_similarity(P[keep], X[keep], fixed_scale=True)
                    r[k] = X[k] - S.apply(P[k])
                res[m] = r
        except ValueError as e:
            out.left_out.append(f"{sid}: {e}")
            continue
        summ = {"n": len(oo), "loo": loo}
        for m in METHODS:
            sp = [_split(res[m][k], np.asarray(o.normal)) for k, o in enumerate(oo)]
            summ[m] = {"normal_rms_um": _rms([a for a, _ in sp]), "face_rms_um": _rms([b for _, b in sp])}
            for k, o in enumerate(oo):
                out.rows.append({"way": "per scan", "scan": sid, "marker": o.marker, "method": m,
                                 "normal_um": sp[k][0] * 1e3, "face_um": sp[k][1] * 1e3})
        out.per_scan[sid] = summ

    # common frame: cones + edges registration, one similarity per method
    T, pose_sigma = _cones_edges(root, params, markers)
    oo = [o for o in obs if o.scan in T]
    if len({o.marker for o in oo}) >= 3:
        P = np.array([photo_of[o.marker] for o in oo])
        nrm = np.array([T[o.scan][:3, :3] @ np.asarray(o.normal) for o in oo])
        for m in METHODS:
            X = np.array([T[o.scan][:3, :3] @ x + T[o.scan][:3, 3] for o, x in zip(oo, pts(oo, m))])
            S = fit_similarity(P, X, fixed_scale=bool(params.photogrammetry_fixed_scale))
            r = X - S.apply(P)
            sp = [_split(r[k], nrm[k]) for k in range(len(oo))]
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
    return out


def format_comparison(c: CentreComparison) -> str:
    """The comparison as text (every scan; the rows are in the JSON)."""
    L = [f"Sticker centres vs photogrammetry (scale {c.scale:.6f}); RMS normal / in the face, um", ""]
    L.append("Per scan (rigid fit to the scan's stickers; 'loo': each point left out of its own fit)")
    tot = {m: ([], []) for m in METHODS}
    for sid, x in c.per_scan.items():
        L.append(f"   {sid:10s} n={x['n']:3d}{' loo' if x['loo'] else '    '}  "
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
