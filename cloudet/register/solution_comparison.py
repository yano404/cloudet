"""Compare two stored adjustments and describe their observations and weights."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cloudet.data.solutions import Solution, load_solutions
from cloudet.register.solution_align import aligned_moves
from cloudet.register.solution_store import solution_doc


KIND_WORDS = {"use_cones": "cones", "use_stickers": "stickers", "use_edges": "ICP overlaps",
              "use_photogrammetry": "photogrammetry"}
HOLD_WORDS = {"hold_sticker_normal": "sticker normal", "hold_sticker_tangent": "sticker in face",
              "hold_photogrammetry": "photogrammetry"}
CLASS_SIGMA = {"markers": ("cones", None), "markers:sticker:normal": ("stickers normal", "sticker_sigma_normal_mm"),
               "markers:sticker:tangent": ("stickers in face", "sticker_sigma_tangent_mm"),
               "photogrammetry": ("photogrammetry", None), "edges": ("ICP overlaps", None)}


def uses_text(doc: dict) -> str:
    """The observations used in the adjustment and whether it allowed cone shifts."""
    from cloudet.register.adjustment_inputs import kinds_text

    observations = kinds_text(doc)
    if (doc.get("params") or {}).get("cone_position_shifts"):
        return observations + " · cone shift"
    return observations


def left_out_text(doc: dict, sol: Solution | None = None) -> str:
    """What a solution leaves out, short: overlaps left out by a decision, cones and stickers unticked (from its
    record), photogrammetry groups, scans."""
    p = doc.get("params") or {}
    parts = [f"overlap {'–'.join(s.replace('scan_', '') for s in e['scans'])}" for e in doc.get("excluded_edges") or []]
    marks = (sol.extra.get("left_out_markers") or []) if sol is not None else []
    for kind, word in (("cone", "cone"), ("sticker", "sticker")):
        mine = [m for m in marks if (m[2] == "sticker") == (kind == "sticker")]
        if mine:
            parts.append(f"{len(mine)} {word}{'s' if len(mine) > 1 else ''}" if len(mine) > 3 else
                         ", ".join(f"{m[1]}@{m[0].replace('scan_', '')}" for m in mine))
    if p.get("photogrammetry_exclude"):
        objects = p["photogrammetry_exclude"]
        labels = objects if isinstance(objects, str) else ", ".join(objects)
        parts.append(f"photo excluded: {labels}")
    parts += [f"scan {s}" for s in doc.get("excluded_scans") or []]
    return " · ".join(parts) or "—"


def _used_markers(doc: dict) -> dict:
    """(scan, marker) -> kind of the marker observations the adjustment used (its observations are the used ones)."""
    return {(o["scan"], o["marker"]): ("sticker" if o.get("kind") == "sticker" else "cone")
            for o in doc.get("observations", [])}


def _frame_text(doc: dict) -> str:
    from cloudet.register.adjustment_inputs import reference_text

    return reference_text(doc) if doc else "—"


# ---------------------------------------------------------------------- Compare solutions


def _differs(da: dict, db: dict) -> list[tuple[str, str, str]]:
    """(what, in a, in b) in the screen's words: the observations used, the overlaps and scans left out, the frame,
    the σ held."""
    pa, pb = da.get("params") or {}, db.get("params") or {}
    out = []
    n_edges = {k: sum(1 for e in d.get("edges", []) if e.get("used")) for k, d in (("a", da), ("b", db))}
    for key, word in KIND_WORDS.items():
        a, b = pa.get(key, True), pb.get(key, True)
        if a != b:
            if key == "use_edges":
                out.append((word, f"{n_edges['a']} used" if a else "none", f"{n_edges['b']} used" if b else "none"))
            else:
                out.append((word, "used" if a else "none", "used" if b else "none"))
    la, lb = left_out_text(da), left_out_text(db)
    if la != lb:
        out.append(("left out", la, lb))
    ua, ub = _used_markers(da), _used_markers(db)
    for kind, word in (("cone", "cones"), ("sticker", "stickers")):
        if (pa.get("use_cones" if kind == "cone" else "use_stickers", True) and
                pb.get("use_cones" if kind == "cone" else "use_stickers", True)):
            only_a = sorted(k for k, v in ua.items() if v == kind and k not in ub)
            only_b = sorted(k for k, v in ub.items() if v == kind and k not in ua)
            if only_a or only_b:
                out.append((f"{word} used", f"{len([k for k, v in ua.items() if v == kind])}"
                            + (f" (+ {', '.join(f'{m}@{s}' for s, m in only_a[:4])}{'…' if len(only_a) > 4 else ''})"
                               if only_a else ""),
                            f"{len([k for k, v in ub.items() if v == kind])}"
                            + (f" (+ {', '.join(f'{m}@{s}' for s, m in only_b[:4])}{'…' if len(only_b) > 4 else ''})"
                               if only_b else "")))
    if _frame_text(da) != _frame_text(db):
        out.append(("frame", _frame_text(da), _frame_text(db)))
    ha = ", ".join(w for k, w in HOLD_WORDS.items() if pa.get(k)) or "none"
    hb = ", ".join(w for k, w in HOLD_WORDS.items() if pb.get(k)) or "none"
    if ha != hb:
        out.append(("σ held", ha, hb))
    if bool(pa.get("variance_components")) != bool(pb.get("variance_components")):
        out.append(("weights", "estimated (VCE)" if pa.get("variance_components") else "as given",
                    "estimated (VCE)" if pb.get("variance_components") else "as given"))
    return out


def _sigmas(doc: dict) -> dict:
    """class word -> its σ as weighted (the prior σ / √weight scale), or a text for those without one σ."""
    p = doc.get("params") or {}
    out = {}
    for k, c in (doc.get("classes") or {}).items():
        word, key = CLASS_SIGMA.get(k, (k, None))
        w = float(c.get("weight_scale", 1.0))
        if key is not None:
            out[word] = f"{float(p.get(key, 0.0)) * 1e3 / np.sqrt(w):.0f} µm"
        elif k == "markers":
            sig = [o.get("sigma_mm") for o in doc.get("observations", []) if o.get("kind") != "sticker"]
            s0 = float(np.median(sig)) if sig else None
            out[word] = f"{s0 * 1e3 / np.sqrt(w):.0f} µm" if s0 else f"weight scale {w:.3f}"
        elif k == "photogrammetry" and p.get("hold_photogrammetry"):
            out[word] = "held as given"
        else:  # σ per point (photogrammetry) or an information (overlaps): the factor on them
            out[word] = f"as given × {1 / np.sqrt(w):.2f}"
    return out


def _what(pair) -> str:
    a, b = (s.replace("scan_", "") for s in pair)
    return f"overlap {a} ↔ {b}"


def _predict_left_out(root, params, keeper: str, leaver: str, dk: dict, dl: dict, cancelled=None):
    """The overlaps and photogrammetry points ``keeper`` uses and ``leaver`` leaves out, each against ``leaver``'s
    prediction (``leaver`` adjusted again from its inputs and settings, as Check does). Returns (rows, note):
    rows (what, test | None, why)."""
    from cloudet.register.adjustment_inputs import inputs_in_use
    from cloudet.data.files import capture_reads
    from cloudet.data.input_versions import InputSnapshot
    from cloudet.data.registration_files import registration_provenance
    from cloudet.register.adjustment_observations import EdgeObservation, PhotogrammetryObservations

    used_k = {(e["source"], e["target"]) for e in dk.get("edges", []) if e.get("used")}
    used_l = {(e["source"], e["target"]) for e in dl.get("edges", []) if e.get("used")}
    pts_k = {p["name"] for p in (dk.get("photogrammetry") or {}).get("points", [])}
    pts_l = {p["name"] for p in (dl.get("photogrammetry") or {}).get("points", [])}
    edges, points = sorted(used_k - used_l), sorted(pts_k - pts_l)
    uk, ul = _used_markers(dk), _used_markers(dl)
    pk, pl = dk.get("params") or {}, dl.get("params") or {}
    marks = sorted(k for k, v in uk.items() if k not in ul
                   and pl.get("use_cones" if v == "cone" else "use_stickers", True))  # one left out by its use check
    if not edges and not points and not marks:
        return [], ""
    not_predicted = ([(_what(p), None, "not predicted") for p in edges]
                     + [(f"photogrammetry {n}", None, "not predicted") for n in points]
                     + [(f"{uk[k]} {k[1]} in {k[0]}", None, "not predicted") for k in marks])
    try:
        with capture_reads(include_missing=True) as leaver_records:
            lp, inp_l = inputs_in_use(root, params, leaver)
            leaver_provenance = registration_provenance(root, leaver)
        InputSnapshot(Path(root), leaver_records).require(
            leaver_provenance, observations=dl.get("observation_versions"))
        with capture_reads(include_missing=True) as keeper_records:
            _kp, inp_k = inputs_in_use(root, params, keeper)
            keeper_provenance = registration_provenance(root, keeper)
        InputSnapshot(Path(root), keeper_records).require(
            keeper_provenance, observations=dk.get("observation_versions"))
    except (ValueError, OSError) as error:
        return not_predicted, str(error)
    wl = {k: float(c["weight_scale"]) for k, c in (dl.get("classes") or {}).items()}
    b = inp_l.adjust(lp, initial_weights=wl)
    if cancelled is not None and cancelled():
        return [], ""
    scales = {k: c.weight_scale for k, c in b.classes.items()}
    wk = {k: float(c["weight_scale"]) for k, c in (dk.get("classes") or {}).items()}
    rows = []
    from cloudet.register.adjustment_observations import MarkerObservation

    by_obs = {(k.scan, k.marker): k for k in b.kinds if isinstance(k, MarkerObservation)}
    for scan, marker in marks:  # a cone / sticker it left out: against its prediction (Check's test)
        ob = next((o for o in (inp_k.markers.observations if inp_k.markers is not None else ())
                   if (o.scan, o.marker) == (scan, marker)), None)
        t = None
        if ob is not None and (scan, marker) not in by_obs:
            from dataclasses import replace as dc_replace

            from cloudet.register.adjustment_observations import marker_observations

            obs = marker_observations(dc_replace(inp_k.markers, observations=[dc_replace(ob, use=True)]),
                                      {s.id for s in inp_k.scans.scans}, {s.id for s in inp_k.scans.enabled()}, None)
            if obs:
                try:
                    t = obs[0].prediction_test(b.solution, scales, None, None)
                except (KeyError, ValueError):
                    t = None
        rows.append((f"{uk[(scan, marker)]} {marker} in {scan}", t, "" if t is not None else "not predicted"))
    by_pair = {(e.source, e.target): e for e in inp_k.edges}
    for pair in edges:
        e = by_pair.get(pair)
        t = EdgeObservation(e).prediction_test(b.solution, scales.get("edges", wk.get("edges", 1.0))) if e else None
        rows.append((_what(pair), t, "" if t is not None else "not predicted"))
    b_photo = next((k for k in b.kinds if isinstance(k, PhotogrammetryObservations) and k.k), None)
    photo = inp_k.photogrammetry
    for name in points:
        t, why = None, "not predicted: no photogrammetry in it"
        if b_photo is not None and photo is not None and name in photo.names:
            j = photo.names.index(name)
            t = b_photo.point_prediction_test(b.solution, photo.markers[j], photo.xyz[j],
                                              photo.covariance[3 * j: 3 * j + 3, 3 * j: 3 * j + 3],
                                              scales.get("photogrammetry", wk.get("photogrammetry", 1.0)))
            why = "" if t is not None else "not predicted: its sticker is not in it"
        rows.append((f"photogrammetry {name}", t, why))
    return rows, ""


def _alignment_inputs(root, da: dict, db: dict) -> dict:
    """What :func:`cloudet.register.solution_align.aligned_moves` needs of two solutions' documents: their poses, the
    scans' box points and centres, the scan "the fixed scan" aligns by (a's reference scan, else b's)."""
    from cloudet.register.solution_align import scan_box_points

    Ta = {s: np.asarray(T, float) for s, T in (da.get("transforms") or {}).items()}
    Tb = {s: np.asarray(T, float) for s, T in (db.get("transforms") or {}).items()}
    centres = {s: (da.get("scans") or {}).get(s, {}).get("center") or (db.get("scans") or {}).get(s, {}).get("center")
               for s in set(Ta) | set(Tb)}
    fixed = next((d.get("reference", {}).get("scan") for d in (da, db)
                  if (d.get("reference") or {}).get("kind") == "scan"), None)
    return {"Ta": Ta, "Tb": Tb, "points": scan_box_points(root, sorted(set(Ta) | set(Tb)), centres),
            "centres": centres, "fixed": fixed}


def compare_solutions(root: str | Path, params, a: str, b: str, *, cancelled=None) -> dict:
    """Two solutions (ids; ``IN_USE`` for the one in use without a record). Returns, in the order shown:
    {"differs": [(what, in a, in b)], "moves": Aligned (each scan's difference after the two are put on each
    other by all scans; "align": what to align them again another way), "left_out": [{"leaver", "keeper", "rows":
    [(what, test, why)], "total": (chi2, dof, p) | None, "note"}], "sigmas": {word: (a, b)}, "inputs": [...]}.
    The observations one uses and the other leaves out are tested against the one that leaves them out (its
    prediction, Baarda), that solution adjusted again from its inputs and settings as Check does. The weights
    used for an overlap's prediction when the solution leaving them out uses none are the other's."""
    from scipy.stats import chi2 as chi2_dist

    sols = {r.id: r for r in load_solutions(root)}
    da, db = solution_doc(root, a), solution_doc(root, b)
    out: dict = {"a": a, "b": b, "differs": _differs(da, db), "left_out": []}
    out["align"] = _alignment_inputs(root, da, db)
    out["moves"] = aligned_moves(**out["align"])
    ra, rb = sols.get(a), sols.get(b)
    out["inputs"] = ([k for k in sorted(set(ra.inputs) | set(rb.inputs))
                      if k not in ("settings", "edge_exclusions")
                      and ra.inputs.get(k, {}).get("sha256") != rb.inputs.get(k, {}).get("sha256")]
                     if ra is not None and rb is not None else [])
    for keeper, leaver, dk, dl in ((a, b, da, db), (b, a, db, da)):
        rows, note = _predict_left_out(root, params, keeper, leaver, dk, dl, cancelled)
        if not rows and not note:
            continue
        tests = [t for _w, t, _y in rows if t is not None]
        total = None
        if tests:
            c2, dof = sum(t.chi2 for t in tests), sum(t.dof for t in tests)
            total = (c2, dof, float(chi2_dist.sf(c2, dof)))
        rows.sort(key=lambda r: (r[1] is None, r[1].p if r[1] is not None else 1.0))
        out["left_out"].append({"leaver": leaver, "keeper": keeper, "rows": rows, "total": total, "note": note})
    sa, sb = _sigmas(da), _sigmas(db)
    out["sigmas"] = {k: (sa.get(k, "not used"), sb.get(k, "not used")) for k in dict.fromkeys(list(sa) + list(sb))}
    return out
