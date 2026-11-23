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
   (pairs with 3+ common stickers).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

__all__ = ["format_report", "registration_report"]


def _not_exported(root: Path, scans) -> list[dict]:
    from cloudet.project.group_files import scan_group_docs
    from cloudet.registration.multiscan import scan_dir, sticker_table

    ids = [s.id for s in scans.enabled() if (scan_dir(root, s.id) / "groups").is_dir()]
    if not ids:
        return []
    rows, _merged = sticker_table(root, ids, diameter_mm=20.32, sigma_mm=0.1)
    circles = {}
    for sid in ids:
        docs, _bad = scan_group_docs(scan_dir(root, sid))
        for d in docs:
            for c in (d.get("fit") or {}).get("circles") or []:
                circles[(sid, f"{d.get('name')}/cir{c.get('circle_index', 0)}")] = c
    out = []
    for r in rows:
        if not (r.selected and not r.used):
            continue
        c = circles.get((r.scan, r.source), {})
        failed = next((rec for rec in (c.get("rim_refit") or {}, c.get("rim_finish") or {}) if rec.get("failed")), {})
        by_hand = bool(failed) or r.quick_fit
        out.append({
            "scan": r.scan, "circle": r.source, "name": r.name,
            "reason": next((w for w in r.warnings if "not exported" in w), "not exported"),
            "moved_mm": failed.get("moved_mm"),
            "fix": "fit it by hand (Fit marker on a rim selection)" if by_hand
                   else "fitting cannot fix it (no marker point)",
        })
    return out


def registration_report(root: str | Path, params=None, *, previous: dict | None = None) -> dict:
    """The report (JSON-able) of the project's saved registration."""
    from cloudet.project.store import load_settings
    from cloudet.registration.adjust import adjust
    from cloudet.registration.markers import MarkerSet, load_markers
    from cloudet.registration.run import (
        held_classes,
        load_edges,
        load_registration,
        with_sticker_sigmas,
    )
    from cloudet.registration.scans import ScanSet, load_scans
    from cloudet.registration.se3 import apply

    root = Path(root)
    scans = load_scans(root)
    if scans is None:
        raise FileNotFoundError(f"no scans.json in {root}")
    doc = load_registration(root)
    if doc is None:
        raise FileNotFoundError(f"no registration in {root} (cloudet register first)")
    params = params or load_settings(root).registration
    markers = load_markers(root) or MarkerSet()
    edges = load_edges(root, scans)
    ce_doc = load_registration(root, "cones_edges")
    rep: dict = {"transforms_created": doc.get("created"), "params": doc.get("params"),
                 "not_exported": _not_exported(root, scans)}

    sigma0 = {"markers:sticker:normal": params.sticker_sigma_normal_mm, "markers:sticker:tangent": params.sticker_sigma_tangent_mm}
    rep["classes"] = {k: {"count": c["count"], "variance_factor": c["variance_factor"],
                          "sigma_factor": float(np.sqrt(c["variance_factor"])) if c["variance_factor"] == c["variance_factor"] else None,
                          "weight_scale": c["weight_scale"],
                          **({"sigma_est_mm": sigma0[k] / np.sqrt(c["weight_scale"])} if k in sigma0 else {})}
                      for k, c in doc["classes"].items()}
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
    st = [o for o in doc["observations"] if o["kind"] == "sticker" and o["marker"] in common
          and o.get("residual_normal_mm") is not None]
    rep["common_stickers"] = len(common)
    rep["sticker_rms_um"] = ({"normal": float(np.sqrt(np.mean([o["residual_normal_mm"] ** 2 for o in st])) * 1e3),
                              "tangent": float(np.sqrt(np.mean([o["residual_tangent_mm"] ** 2 for o in st])) * 1e3)}
                             if st else None)
    rep["sticker_top_normal"] = [(o["scan"], o["marker"], o["residual_normal_mm"] * 1e3)
                                 for o in sorted(st, key=lambda o: -abs(o["residual_normal_mm"]))[:10]]
    rep["sticker_top_tangent"] = [(o["scan"], o["marker"], o["residual_tangent_mm"] * 1e3)
                                  for o in sorted(st, key=lambda o: -o["residual_tangent_mm"])[:10]]

    use = []
    for _p, rec in (edges.records.items() if edges else []):
        ok, _why = rec.acceptance(params)
        if ok:
            r = rec.result
            info = r.with_long_sigma(params.long_sigma_mm) if params.long_sigma_mm > 0 else None
            use.append(r.to_edge(rec.source, rec.target, information=info))
    ms = with_sticker_sigmas(markers, params)
    centers = (edges.centers if edges else None) or None

    loo = []
    for m in sorted(common):
        obs_m = [o for o in ms.observations if o.kind == "sticker" and o.use and o.marker == m and o.normal is not None]
        rest = [o for o in ms.observations if not (o.kind == "sticker" and o.marker == m)]
        try:
            a = adjust(scans, MarkerSet(rest, sigma_mm=markers.sigma_mm), use, centers=centers,
                       variance_components=params.variance_components, fixed_variance=held_classes(params))
        except ValueError as e:
            loo.append({"marker": m, "error": str(e)})
            continue
        ys = [(o, apply(a.transforms[o.scan], np.asarray(o.xyz)), a.transforms[o.scan][:3, :3] @ np.asarray(o.normal))
              for o in obs_m if o.scan in a.transforms]
        if len(ys) < 2:
            continue
        X = np.mean([y for _, y, _ in ys], axis=0)
        for o, y, n in ys:
            r = y - X
            rn = float(r @ n)
            loo.append({"marker": m, "scan": o.scan, "normal_um": rn * 1e3, "tangent_um": float(np.linalg.norm(r - rn * n)) * 1e3})
    ok = [x for x in loo if "error" not in x]
    rep["loo"] = {"n_markers": len({x["marker"] for x in ok}), "n_obs": len(ok),
                  "normal_rms_um": float(np.sqrt(np.mean([x["normal_um"] ** 2 for x in ok]))) if ok else None,
                  "tangent_rms_um": float(np.sqrt(np.mean([x["tangent_um"] ** 2 for x in ok]))) if ok else None,
                  "rows": loo}

    pp = []
    if ce_doc is not None:
        T_ce = {s: np.asarray(T) for s, T in ce_doc["transforms"].items()}
        pairs = defaultdict(set)
        for m in common:
            for a_, b_ in combinations(sorted(seen[m]), 2):
                pairs[(a_, b_)].add(m)
        for (sa, sb), mm in sorted(pairs.items()):
            if len(mm) < 3 or sa not in T_ce or sb not in T_ce:
                continue
            sub = ScanSet([replace(scans.get(sa), fixed=True, enabled=True), replace(scans.get(sb), fixed=False, enabled=True)])
            obs = [o for o in ms.observations if o.kind == "sticker" and o.use and o.marker in mm and o.scan in (sa, sb)]
            try:
                r = adjust(sub, MarkerSet(obs), [], centers=None)
            except ValueError as e:
                pp.append({"pair": f"{sa}-{sb}", "n_stickers": len(mm), "error": str(e)})
                continue
            T_c = np.linalg.inv(T_ce[sa]) @ T_ce[sb]
            pts = np.array([o.xyz for o in obs if o.scan == sb])
            nrm = np.array([o.normal for o in obs if o.scan == sb])
            d = np.array([apply(r.transforms[sb], p) - apply(T_c, p) for p in pts])
            dn = np.einsum("ij,ij->i", d, nrm)
            dt = np.linalg.norm(d - dn[:, None] * nrm, axis=1)
            c = edges.centers.get(sb) if edges and edges.centers else None
            pp.append({"pair": f"{sa}-{sb}", "n_stickers": len(mm), "at_stickers_mean_um": float(np.linalg.norm(d.mean(axis=0)) * 1e3),
                       "normal_rms_um": float(np.sqrt(np.mean(dn ** 2)) * 1e3), "tangent_rms_um": float(np.sqrt(np.mean(dt ** 2)) * 1e3),
                       "at_scan_center_um": None if c is None else float(np.linalg.norm(apply(r.transforms[sb], c) - apply(T_c, c)) * 1e3)})
    rep["sticker_only_vs_cones_edges"] = pp
    if previous is not None:
        prev = {x["pair"]: x for x in previous.get("sticker_only_vs_cones_edges", [])}
        rep["vs_previous"] = {x["pair"]: {"before_um": prev[x["pair"]].get("at_stickers_mean_um", prev[x["pair"]].get("at_stickers_mean_norm_um")),
                                          "after_um": x.get("at_stickers_mean_um")} for x in pp if x["pair"] in prev}
    return rep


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
        sf = "nan" if c["sigma_factor"] is None else f"{c['sigma_factor']:.3f}"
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
    return "\n".join(L) + "\n"
