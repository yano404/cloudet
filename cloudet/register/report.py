"""A report on a project's saved registration (``cloudet register --report``).

Read from the saved files; the registration itself is not redone. The
leave-one-sticker-out and sticker-only checks run small adjustments here,
nothing is saved. Sections:

1. circles not exported (scan, circle, name, why, how far a rim fit moved,
   whether fitting by hand can fix it),
2. variance factors and the estimated sticker sigmas,
3. scan pose 1σ, 4. edges (χ²/dof),
5. sticker residuals (normal / in the face) of stickers seen by 2+ scans
   (one seen by a single scan has no residual),
6. leave one sticker out, 7. sticker-only pair poses against cones + edges
   (pairs with 3+ common stickers),
8. the two centres of each exported sticker: the rim fit's (``xyz``) and
   Detect's independent one (``xyz_detect``), their in-face distance per
   scan (median, and the length of the mean vector: the part common to the
   scan) and every observation farther apart than 0.3 mm.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from cloudet.data.markers import MarkerSet, load_markers
from cloudet.data.observation_ownership import resolve_position_cones
from cloudet.data.pose_files import centre_sigmas, read_pose_snapshot, with_centre_sigmas
from cloudet.data.registration_files import load_registration
from cloudet.data.scans import ScanSet, load_scans
from cloudet.data.settings import load_settings
from cloudet.data.constants import STICKER_CENTRE_WARNING_MM
from cloudet.core.plane_geometry import split_normal_component
from cloudet.core.se3 import apply, rotate_vector
from cloudet.register import adjust as adjustment_solver
from cloudet.register.adjustment_inputs import accepted_edges, exclusions_for, held_classes, in_use, with_sticker_sigmas
from cloudet.register.adjustment_types import AdjustOptions
from cloudet.register.overlaps import load_edges

__all__ = ["centre_differences", "format_report", "registration_report"]



def centre_differences(markers) -> dict:
    """The rim fit's and Detect's sticker points (``xyz`` / ``xyz_detect``)
    of every exported sticker observation: the in-face difference (Detect's
    minus the rim fit's, scan frame), per observation and per scan."""
    rows, missing = [], []
    for observation in markers.observations:
        if observation.kind != "sticker" or not observation.use or observation.normal is None:
            continue
        circle = observation.note.split(";")[0]
        if observation.xyz_detect is None:
            missing.append({"scan": observation.scan, "marker": observation.marker, "circle": circle})
            continue
        difference = np.asarray(observation.xyz_detect) - np.asarray(observation.xyz)
        _, tangent = split_normal_component(difference, np.asarray(observation.normal))
        rows.append({"scan": observation.scan, "marker": observation.marker, "circle": circle,
                     "in_face_mm": float(np.linalg.norm(tangent)), "vector_mm": tangent.tolist()})
    scans = {}
    for scan in dict.fromkeys(row["scan"] for row in rows):
        displacements = np.array([row["vector_mm"] for row in rows if row["scan"] == scan])
        distances = np.linalg.norm(displacements, axis=1)
        scans[scan] = {"n": int(len(displacements)), "median_mm": float(np.median(distances)),
                       "max_mm": float(distances.max()), "mean_vector_mm": float(np.linalg.norm(displacements.mean(axis=0)))}
    return {"rows": rows, "missing": missing, "scans": scans}

def _reported_variances(document):
    settings = document.get("params") or {}
    sticker_sigmas = {f"markers:sticker:{direction}": settings[f"sticker_sigma_{direction}_mm"]
                      for direction in ("normal", "tangent") if settings.get(f"sticker_sigma_{direction}_mm") is not None}
    classes = {}
    for name, stats in document["classes"].items():
        variance = stats["variance_factor"]
        factor = None if variance is None or np.isnan(variance) else variance
        entry = {"count": stats["count"], "variance_factor": factor,
                 "sigma_factor": None if factor is None else float(np.sqrt(factor)),
                 "weight_scale": stats["weight_scale"]}
        if name in sticker_sigmas:
            entry["sigma_est_mm"] = sticker_sigmas[name] / np.sqrt(stats["weight_scale"])
        classes[name] = entry
    return classes


def registration_report(root: str | Path, params=None, *, previous: dict | None = None, sticker_inspection=None) -> dict:
    """Report the saved registration, adding the supplied sticker inspection when available."""
    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    doc = load_registration(root)
    if doc is None:
        raise FileNotFoundError(f"no registration in {root} (cloudet register first)")
    try:
        snapshot = read_pose_snapshot(root)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile):
        snapshot = None
    if snapshot is not None and snapshot.matches(doc):
        doc = with_centre_sigmas(doc, centre_sigmas(snapshot))
    params, _ = in_use(root, params or load_settings(root).registration)
    markers = load_markers(root) or MarkerSet()
    edges = load_edges(root, scans)
    ce_doc = load_registration(root, "cones_edges")
    rep: dict = {"transforms_created": doc.get("created"), "params": doc.get("params"),
                 "not_exported": [] if sticker_inspection is None else sticker_inspection(root, scans)}

    rep["classes"] = _reported_variances(doc)
    rep["scans"] = {s: {"t_std_max_um": d["translation_std_max_mm"] * 1e3, "r_std_max_urad": d["rotation_std_max_urad"],
                        "hops": d["hops"]} for s, d in doc["scans"].items()}
    rep["edges"] = [{"edge": f"{e['source']}->{e['target']}", "used": e["used"],
                     **({"chi2_dof": e["chi2"] / max(e["dof"], 1)} if "chi2" in e else {}),
                     **({"reason": e["reason"]} if "reason" in e else {})} for e in doc["edges"]]

    seen = defaultdict(set)
    for o in markers.observations:
        if o.kind == "sticker" and o.use:
            seen[o.marker].add(o.scan)
    common = {m for m, s in seen.items() if len(s) >= 2}
    rep["common_stickers"] = len(common)
    rep.update(_sticker_residual_summary(doc["observations"], common))

    use, _status = accepted_edges(edges, params, exclusions=exclusions_for(root))  # those the saved one left out
    ms = with_sticker_sigmas(markers, params)
    centers = (edges.centers if edges else None) or None

    rep["loo"] = _leave_out_stickers(scans, ms, use, centers, params, common)
    pp = _sticker_only_pairs(ce_doc, scans, ms, edges, common, seen)
    rep["sticker_only_vs_cones_edges"] = pp
    rep["centres"] = centre_differences(markers)
    if previous is not None:
        before = _comparable_sticker_means(previous.get("sticker_only_vs_cones_edges") or ())
        after = _comparable_sticker_means(pp)
        rep["vs_previous"] = {pair: {"before_um": before[pair], "after_um": value}
                              for pair, value in after.items() if pair in before}
    return rep


def _comparable_sticker_means(rows):
    values = {}
    for row in rows:
        pair, mean = row.get("pair"), row.get("at_stickers_mean_um")
        if ("error" not in row and isinstance(pair, str) and type(mean) in (int, float)
                and 0 <= mean <= np.finfo(float).max):
            values[pair] = mean
    return values


def _sticker_residual_summary(observations, shared):
    """Summarize observations of stickers seen by more than one scan."""
    rows = [row for row in observations if row["kind"] == "sticker" and row["marker"] in shared
            and row.get("residual_normal_mm") is not None]
    rms = ({"normal": float(np.sqrt(np.mean([row["residual_normal_mm"] ** 2 for row in rows])) * 1e3),
            "tangent": float(np.sqrt(np.mean([row["residual_tangent_mm"] ** 2 for row in rows])) * 1e3)}
           if rows else None)
    normal = sorted(rows, key=lambda row: -abs(row["residual_normal_mm"]))[:10]
    tangent = sorted(rows, key=lambda row: -row["residual_tangent_mm"])[:10]
    return {
        "sticker_rms_um": rms,
        "sticker_top_normal": [(row["scan"], row["marker"], row["residual_normal_mm"] * 1e3) for row in normal],
        "sticker_top_tangent": [(row["scan"], row["marker"], row["residual_tangent_mm"] * 1e3) for row in tangent],
    }


def _leave_out_stickers(scans, markers, edges, centers, params, common):
    """Leave out each shared sticker and report its observations' residuals."""
    checks = []
    resolved = resolve_position_cones(markers, scans)
    for marker in sorted(common):
        excluded_readings = [
            observation for observation in markers.observations
            if observation.kind == "sticker" and observation.use
            and observation.marker == marker and observation.normal is not None
        ]
        remaining = [observation for observation in resolved.observations
                     if not (observation.kind == "sticker" and observation.marker == marker)]
        try:
            adjusted = adjustment_solver.adjust(
                scans, MarkerSet(remaining, sigma_mm=markers.sigma_mm), edges,
                options=AdjustOptions(centers=centers, variance_components=params.variance_components,
                                      fixed_variance=held_classes(params)),
            )
        except ValueError as error:
            checks.append({"marker": marker, "error": str(error)})
            continue
        placed = [(observation, apply(adjusted.transforms[observation.scan], np.asarray(observation.xyz)),
                   rotate_vector(adjusted.transforms[observation.scan], np.asarray(observation.normal)))
                  for observation in excluded_readings if observation.scan in adjusted.transforms]
        if len(placed) < 2:
            continue
        mean_point = np.mean([point for _, point, _ in placed], axis=0)
        for observation, point, face_normal in placed:
            normal, tangent = split_normal_component(point - mean_point, face_normal)
            checks.append({"marker": marker, "scan": observation.scan, "normal_um": float(normal) * 1e3,
                           "tangent_um": float(np.linalg.norm(tangent)) * 1e3})
    measured = [check for check in checks if "error" not in check]
    return {"n_markers": len({check["marker"] for check in measured}), "n_obs": len(measured),
            "normal_rms_um": float(np.sqrt(np.mean([check["normal_um"] ** 2 for check in measured]))) if measured else None,
            "tangent_rms_um": float(np.sqrt(np.mean([check["tangent_um"] ** 2 for check in measured]))) if measured else None,
            "rows": checks}


def _sticker_only_pairs(reference, scans, markers, edges, common, seen):
    """Compare sticker-only adjustments of each pair with the saved reference."""
    pp = []
    if reference is not None:
        T_ce = {s: np.asarray(T) for s, T in reference["transforms"].items()}
        pairs = defaultdict(set)
        for m in common:
            for a_, b_ in combinations(sorted(seen[m]), 2):
                pairs[(a_, b_)].add(m)
        for (sa, sb), mm in sorted(pairs.items()):
            if len(mm) < 3 or sa not in T_ce or sb not in T_ce:
                continue
            sub = ScanSet([replace(scans.get(sa), fixed=True, enabled=True), replace(scans.get(sb), fixed=False, enabled=True)])
            obs = [o for o in markers.observations if o.kind == "sticker" and o.use and o.marker in mm and o.scan in (sa, sb)]
            try:
                r = adjustment_solver.adjust(sub, MarkerSet(obs))
            except ValueError as e:
                pp.append({"pair": f"{sa}-{sb}", "n_stickers": len(mm), "error": str(e)})
                continue
            comparison = np.linalg.inv(T_ce[sa]) @ T_ce[sb]
            points = np.array([o.xyz for o in obs if o.scan == sb])
            normals = np.array([o.normal for o in obs if o.scan == sb])
            normals = rotate_vector(comparison, normals.T).T
            sticker_pose = r.transforms[sb]
            differences = apply(sticker_pose, points) - apply(comparison, points)
            normal, tangent_vectors = split_normal_component(differences, normals)
            tangent = np.linalg.norm(tangent_vectors, axis=1)
            centre = edges.centers.get(sb) if edges and edges.centers else None
            pp.append({
                "pair": f"{sa}-{sb}", "n_stickers": len(mm),
                "at_stickers_mean_um": float(np.linalg.norm(differences.mean(axis=0)) * 1e3),
                "normal_rms_um": float(np.sqrt(np.mean(normal ** 2)) * 1e3),
                "tangent_rms_um": float(np.sqrt(np.mean(tangent ** 2)) * 1e3),
                "at_scan_center_um": None if centre is None else float(
                    np.linalg.norm(apply(sticker_pose, centre) - apply(comparison, centre)) * 1e3),
            })
    return pp


def format_report(rep: dict) -> str:
    """The report as text; every list in full (nothing cut)."""
    L = [f"Registration report (transforms.json {rep.get('transforms_created')})", ""]
    ne = rep["not_exported"]
    L.append(f"1. Circles not exported: {len(ne)}")
    for x in ne:
        mv = "" if x.get("moved_mm") is None else f", rim fit moved {x['moved_mm']:.2f} mm"
        L.append(f"   {x['scan']:8s} {x['circle']:10s} {x['name'] or '':6s} -> {x['fix']}{mv}")
        L.append(f"       {x['reason']}")
    L += ["", "2. Variance factors (sqrt) and sticker sigma estimates"]
    for k, c in rep["classes"].items():
        sf = "not estimated" if c["sigma_factor"] is None else f"{c['sigma_factor']:.3f}"
        L.append(f"   {k:26s} n={c['count']:4d} sqrt(VF)={sf}" + (f"  sigma_est={c['sigma_est_mm']:.3f} mm" if "sigma_est_mm" in c else ""))
    L += ["", "3. Scan pose 1-sigma (max translation at the scan centre / max rotation)"]
    for s, d in rep["scans"].items():
        L.append(f"   {s:10s} {d['t_std_max_um']:7.1f} um  {d['r_std_max_urad']:7.1f} urad  hops {d['hops']}")
    L += ["", "4. Edges (chi2/dof)"]
    for e in rep["edges"]:
        L.append(f"   {e['edge']:20s} " + (f"{e['chi2_dof']:.2f}" if "chi2_dof" in e else f"not used ({e.get('reason', '')})"))
    L.append("")
    if rep["sticker_rms_um"]:
        L.append(f"5. Sticker residuals, {rep['common_stickers']} stickers seen by 2+ scans: RMS normal "
                 f"{rep['sticker_rms_um']['normal']:.0f} um, tangent {rep['sticker_rms_um']['tangent']:.0f} um")
        L.append("   top normal:  " + ", ".join(f"{s} {m} {v:+.0f}" for s, m, v in rep["sticker_top_normal"]))
        L.append("   top tangent: " + ", ".join(f"{s} {m} {v:.0f}" for s, m, v in rep["sticker_top_tangent"]))
    else:
        L.append("5. Sticker residuals: no sticker seen by 2+ scans")
    lo = rep["loo"]
    L.append("")
    L.append(f"6. Leave one sticker out: {lo['n_markers']} stickers, {lo['n_obs']} obs"
             + ("" if lo["normal_rms_um"] is None else f"; normal RMS {lo['normal_rms_um']:.0f} um, tangent RMS {lo['tangent_rms_um']:.0f} um"))
    L += ["", "7. Sticker-only pair pose vs cones + edges (pairs with 3+ common stickers)"]
    if not rep["sticker_only_vs_cones_edges"]:
        L.append("   none")
    for x in rep["sticker_only_vs_cones_edges"]:
        if "error" in x:
            L.append(f"   {x['pair']:16s} n={x['n_stickers']:2d}  {x['error']}")
            continue
        L.append(f"   {x['pair']:16s} n={x['n_stickers']:2d}  at stickers {x['at_stickers_mean_um']:6.0f} um  "
                 f"(normal RMS {x['normal_rms_um']:.0f}, tangent RMS {x['tangent_rms_um']:.0f})"
                 + ("" if x["at_scan_center_um"] is None else f"  at scan centre {x['at_scan_center_um']:.0f} um"))
    for k, v in (rep.get("vs_previous") or {}).items():
        L.append(f"   vs previous {k}: {v['before_um']:.0f} -> {v['after_um']:.0f} um")
    ce = rep.get("centres") or {"rows": [], "missing": [], "scans": {}}
    L += ["", f"8. Rim fit's vs Detect's centre (in the face), {len(ce['rows'])} sticker observations"
              + (f"; {len(ce['missing'])} without Detect's centre (Detect found no raised disc, or one more "
                 "than 1 mm away: another edge's; or measured before the rim check kept it)" if ce["missing"] else "")]
    for sid, x in ce["scans"].items():
        L.append(f"   {sid:10s} n={x['n']:3d}  median {x['median_mm'] * 1e3:4.0f} um  max {x['max_mm'] * 1e3:5.0f} um  "
                 f"mean vector {x['mean_vector_mm'] * 1e3:4.0f} um")
    far = sorted((r for r in ce["rows"] if r["in_face_mm"] > STICKER_CENTRE_WARNING_MM), key=lambda r: -r["in_face_mm"])
    L.append(f"   farther apart than {STICKER_CENTRE_WARNING_MM * 1e3:.0f} um: {len(far)}")
    for r in far:
        L.append(f"     {r['scan']:8s} {r['marker']:6s} {r['circle']:10s} {r['in_face_mm'] * 1e3:5.0f} um")
    for r in ce["missing"]:
        L.append(f"   no Detect centre: {r['scan']} {r['marker']} {r['circle']}")
    return "\n".join(L) + "\n"
