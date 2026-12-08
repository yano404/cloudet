"""The OBSERVATIONS table's rows (layout design R1, R1a, R5), made from the inputs, so the table is there before any
adjustment: every cone observation (markers.json), every sticker, every photogrammetry point (one row a point, also
those tied to no sticker and those left out), every ICP overlap computed. Each row carries its prior σ and where
that σ comes from ("σ obs": a file, its default, or a setting; no VCE factor mixed in) and, when an adjustment is
given, its residual and test from that adjustment. No Qt here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["ObsRow", "observation_rows", "pair_text", "short_scan", "TEST_NOTE"]

TEST_NOTE = "σ obs = prior σ of the observation; the test uses σ obs / √(weight scale)"


def short_scan(s: str) -> str:
    """``scan_8`` → ``8`` (other names as they are)."""
    return s[5:] if s.startswith("scan_") else s


def pair_text(a: str, b: str) -> str:
    return f"{short_scan(a)} ↔ {short_scan(b)}"


@dataclass
class ObsRow:
    kind: str  # cone | sticker | photogrammetry | ICP overlap
    scans: str
    target: str
    sigma: str  # σ obs, with where it comes from
    status: str  # use | not used (…) | no sticker | left out (…)
    key: tuple  # ("cone", scan, name) | ("sticker", scan, name) | ("photo", name) | ("overlap", a, b)
    residual: str = ""
    test: str = ""
    p: float | None = None
    use: bool = True  # the use check: what the next Adjust does with it (as far as the row decides)
    switchable: bool = True  # the check can be changed here; else why not is in ``status``
    note: str = ""  # the optional reason (an overlap's recorded reason, a cone's / sticker's note, the pair's)
    note_editable: bool = False
    differs: bool = False  # "*": the solution shown and the next Adjust treat it differently
    source: str = ""
    position_ids: tuple[str, ...] = ()
    photogrammetry: str = ""


def _um(v) -> str:
    if v is None:
        return ""
    return f"{float(np.linalg.norm(v)) * 1e3:.0f} µm"


def _test(t: dict | None) -> tuple[str, float | None]:
    return ("", None) if not t else (f"Baarda, {t['dof']} dof", float(t["p"]))


def _photo_sigma(p, file_sigma, params) -> str:
    if p.covariance is not None:
        d = np.sqrt(np.diag(np.asarray(p.covariance, float)))
        return ("/".join(f"{v:.2f}" for v in d) if not np.allclose(d, d[0]) else f"{d[0]:g}") + " (file)"
    if p.sigma_mm is not None:
        return f"{p.sigma_mm:g} (file)"
    if file_sigma is not None:
        return f"{file_sigma:g} (file default)"
    return f"{params.photogrammetry_sigma_mm:g} (setting)"


def sticker_pairs(root):
    from cloudet.data.photogrammetry import load_matches

    try:
        matches = load_matches(root)
    except (OSError, ValueError):
        matches = None
    return {pair.marker: pair for pair in matches.used_pairs()} if matches is not None else {}


def observation_rows(root: str | Path, params, doc: dict | None, *, scans=None) -> list[ObsRow]:
    """Every observation of the project's inputs as a row; ``doc``: the adjustment whose residuals and tests are
    shown (None: before adjusting, those columns empty)."""
    from cloudet.data.overlap_exclusions import load_edge_exclusions
    from cloudet.register import overlaps as edges_mod
    from cloudet.data.markers import load_markers
    from cloudet.data.cone_sources import is_polyworks_cones, source_file
    from cloudet.register.photo_matching import excluded_groups, photo_group
    from cloudet.data.photogrammetry import load_matches, load_photogrammetry
    from cloudet.data.scans import load_scans

    root = Path(root)
    doc = doc or {}
    rows: list[ObsRow] = []
    fitted = {(o["scan"], o["marker"]): o for o in doc.get("observations", [])}
    ms = load_markers(root)
    scans = load_scans(root) if scans is None else scans
    positions = {} if scans is None else scans.position_representatives()
    pairs_by_marker = sticker_pairs(root)

    def position_ids(*ids):
        return tuple(dict.fromkeys(scans.get(s).position_key for s in ids if scans is not None and s in scans))

    seen: dict[str, list[str]] = {}
    from cloudet.data.position_migration import resolve_position

    for o in ms.observations if ms is not None else ():
        if scans is not None:
            o = resolve_position(scans, o)
        if o.use:
            seen.setdefault(o.marker, []).append(o.scan)
        pid = o.position_key
        members = scans.members(pid) if scans is not None and pid else []
        enabled = next((scan for scan in members if scan.enabled), None)
        fit_key = (positions.get(enabled.id, enabled.id) if enabled else o.scan, o.marker)
        f = fitted.get(fit_key, {})
        test, p = _test(f.get("test"))
        if o.kind == "sticker":
            kind, used = "sticker", params.use_stickers
            sigma = f"{params.sticker_sigma_normal_mm:g} / {params.sticker_sigma_tangent_mm:g} (setting)"
        else:
            kind, used = "cone", params.use_cones
            sigma = (f"{o.sigma_mm:g} (file)" if o.sigma_mm is not None else
                     f"{ms.sigma_mm:g} (file default)" if ms.sigma_mm is not None else "— (none)")
        status = "use" if o.use and used else "not used (setting)" if o.use else "left out"
        switchable, note_editable = True, True
        if kind == "sticker":
            # a sticker without its silver-dot point is read as not used whatever the file says: not switched
            # here (Mark measures it); a used sticker's note is not kept by Mark's next export: written only with
            # its use unticked (a sticker set not used keeps its note)
            if not o.has_dot_point() or o.dot_point_error():
                switchable, status = False, "not used: no silver-dot point (Mark: Measure marker points)"
            note_editable = not o.use
        in_doc = fit_key in fitted
        no_scan = kind == "cone" and pid and enabled is None
        unassigned = kind == "cone" and not pid and is_polyworks_cones(source_file(o.source))
        if no_scan or unassigned:
            status, switchable, note_editable = ("no scan at this position" if no_scan else "not in a position",
                                                  False, False)
        keys = (pid,) if pid else () if unassigned else position_ids(o.scan)
        shown_scans = short_scan(o.scan)
        if kind == "cone":
            if keys and keys[0] and scans is not None:
                shown_scans = ", ".join(s.id for s in scans.members(keys[0])) or "—"
            else:
                shown_scans = "—" if unassigned or (scans is not None and o.scan not in scans) else o.scan
        pair = pairs_by_marker.get(o.marker) if kind == "sticker" else None
        photo = pair.photo if pair else "—" if kind == "sticker" else ""
        if pair and pair.distance_mm is not None:
            photo += f" · {pair.distance_mm:.3g} mm"
        use = bool(o.use and not (no_scan or unassigned))
        rows.append(ObsRow(kind, shown_scans, f"{o.marker} · xyz", sigma, status, (kind, o.scan, o.marker),
                           _um(f.get("residual_mm")), test, p, use=use, switchable=switchable, note=o.note,
                           note_editable=note_editable, differs=bool(doc) and in_doc != bool(use and used), source=o.source,
                           position_ids=keys, photogrammetry=photo))

    try:
        points = load_photogrammetry(root)
    except (OSError, ValueError):
        points = None
    try:
        matches = load_matches(root)
    except (OSError, ValueError):
        matches = None
    used_pairs = {p.photo: p for p in (matches.used_pairs() if matches is not None else [])}
    excl_pairs = {p.photo: p for p in (matches.pairs if matches is not None else []) if p.excluded}
    fitted_photo = {p["name"]: p for p in (doc.get("photogrammetry") or {}).get("points", [])}
    left_groups = excluded_groups(params)
    for pt in points.points if points is not None else ():
        pair = used_pairs.get(pt.name)
        marker = pair.marker if pair is not None else None
        scans_of = sorted(set(seen.get(marker, [])), key=lambda s: (len(s), s)) if marker else []
        if not pt.use:
            status = "left out (use: false)"
        elif pt.name in excl_pairs:
            status = "left out (match excluded)"
        elif pair is None:
            status = "no sticker"
        elif photo_group(pt.name) in left_groups:
            status = f"left out ({photo_group(pt.name)} group)"
        elif not params.use_photogrammetry:
            status = "not used (setting)"
        else:
            status = "use"
        f = fitted_photo.get(pt.name, {})
        test, p = _test(f.get("test"))
        excl = excl_pairs.get(pt.name)
        target = f"{pt.name} · xyz" + (f" ↔ {marker or (excl.marker if excl else '')}" if (marker or excl) else "")
        # switched here: its pair with a sticker (used / excluded); a point without a pair, set use: false in the
        # file or of a detector left out in the settings cannot be (status says why)
        switchable = pt.use and (pair is not None or excl is not None) and photo_group(pt.name) not in left_groups
        use_now = status == "use" or (status == "not used (setting)")
        note = (excl.note if excl is not None else pair.note if pair is not None else "") or ""
        rows.append(ObsRow("photogrammetry", ", ".join(short_scan(s) for s in scans_of) or "—", target,
                           _photo_sigma(pt, points.sigma_mm, params), status, ("photo", pt.name),
                           _um(f.get("residual_mm")), test, p, use=bool(use_now and pt.use and excl is None
                                                                       and pair is not None),
                           switchable=bool(switchable), note=note,
                           differs=bool(doc) and (pt.name in fitted_photo) != (status == "use"),
                           position_ids=position_ids(*scans_of)))

    from cloudet.register.adjustment_inputs import edge_acceptance

    in_doc = {(e["source"], e["target"]): e for e in doc.get("edges", [])}
    try:
        exclusions = load_edge_exclusions(root)
    except (OSError, ValueError):
        exclusions = []
    left = {e.pair: e for e in exclusions}
    edges = edges_mod.load_edges(root, scans)
    for (a, b), rec in (edges.records.items() if edges is not None else ()):
        if rec.status == "no_overlap":
            continue
        d = in_doc.get((a, b), {})
        test, p = _test(d.get("test") if d.get("used") else None)
        x = left.get(frozenset((a, b)))
        by_rule = False
        if x is not None:
            status = "left out" + (f" {x.date}" if x.date else "")
        else:
            ok, why = edge_acceptance(rec, params, (), positions=positions)
            if not ok:  # the acceptance rule (blocks, inliers) or ICP's result: not a decision to switch
                status, by_rule = (why or str(rec.status)), True
            else:
                status = "use" if params.use_edges else "not used (setting)"
        next_use = x is None and not by_rule and params.use_edges
        chi = f"χ²/dof {d['chi2'] / d['dof']:.2f}" if d.get("dof") else ""
        rows.append(ObsRow("ICP overlap", pair_text(a, b), "6 dof (overlap)", "—", status, ("overlap", a, b),
                           chi, test, p, use=x is None and not by_rule, switchable=not by_rule,
                           note=x.reason if x is not None else "", note_editable=x is not None,
                           differs=bool(doc) and bool(d.get("used")) != next_use, position_ids=position_ids(a, b)))
    return rows
