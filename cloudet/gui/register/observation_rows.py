"""Describe the project observations and their diagnostics for the Register table."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from cloudet.data.markers import load_markers
from cloudet.data.overlap_exclusions import load_edge_exclusions
from cloudet.data.photo_matches import load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.observation_ownership import ObservationExclusion, observation_owner
from cloudet.data.scans import load_scans
from cloudet.register import overlaps as edges_mod
from cloudet.register.adjustment_inputs import edge_acceptance
from cloudet.register.check_refits import RefitState
from cloudet.data.photo_exclusions import excluded_photo_points, excluded_points_by_object, photo_objects_from_assignments

__all__ = ["ObservationViewRow", "load_observation_rows", "overlap_observation_label", "overlap_rule_text", "short_scan", "TEST_NOTE"]

_OVERLAP_REQUIREMENT = re.compile(r"([0-9]+) (blocks|inliers) < ([0-9]+)")
_OVERLAP_QUANTITIES = {"blocks": "overlap blocks", "inliers": "matching overlap points"}


def overlap_rule_text(reason):
    """Show the actual and required counts from a recorded overlap decision."""
    match = _OVERLAP_REQUIREMENT.fullmatch(reason)
    if match is None:
        return reason
    actual, quantity, required = match.groups()
    return f"too few {_OVERLAP_QUANTITIES[quantity]} ({int(actual):,} / {int(required):,} required)"


TEST_NOTE = "σ obs = prior σ of the observation; the test uses σ obs / √(weight scale)"


def short_scan(s: str) -> str:
    """``scan_8`` → ``8`` (other names as they are)."""
    return s[5:] if s.startswith("scan_") else s


def overlap_observation_label(a: str, b: str) -> str:
    return f"{short_scan(a)} ↔ {short_scan(b)}"


@dataclass
class ObservationViewRow:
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
    approximate_check: bool = False
    reading_id: str = ""


def _um(v) -> str:
    if v is None:
        return ""
    return f"{float(np.linalg.norm(v)) * 1e3:.0f} µm"


def _test(t: dict | None) -> tuple[str, float | None, bool]:
    if not t:
        return "", None, False
    if "p" not in t:
        reason = {
            RefitState.NOT_CONVERGED: "Check: the adjustment without this observation did not converge.",
            RefitState.UNSOLVABLE: "Check: the adjustment without this observation could not be solved.",
        }.get(t.get("refit_state"), "Check: the remaining observations do not predict this observation.")
        return reason, None, False
    approximate = t.get("exact") is False
    if approximate:
        method = "Approximate Check: linear test with weights kept fixed"
    elif t.get("exact"):
        method = "Check: this observation was left out and the adjustment recalculated"
    else:
        method = "Baarda"
    return f"{method} ({t['dof']} dof)", float(t["p"]), approximate


def photo_sigma(p, file_sigma, params) -> str:
    """Format photogrammetry uncertainty and its source."""
    if p.covariance is not None:
        d = np.sqrt(np.diag(np.asarray(p.covariance, float)))
        return ("/".join(f"{v:.2f}" for v in d) if not np.allclose(d, d[0]) else f"{d[0]:g}") + " (file)"
    if p.sigma_mm is not None:
        return f"{p.sigma_mm:g} (file)"
    if file_sigma is not None:
        return f"{file_sigma:g} (file default)"
    return f"{params.photogrammetry_sigma_mm:g} (setting)"


def sticker_pairs(matches):
    """Index the active photogrammetry pairs by sticker."""
    return {pair.marker: pair for pair in matches.used_pairs()} if matches is not None else {}


def load_observation_rows(root: str | Path, params, doc: dict | None, *, scans=None, read=None, catalogue=None) -> list[ObservationViewRow]:
    """Every observation of the project's inputs as a row; ``doc``: the adjustment whose residuals and tests are
    shown (None: before adjusting, those columns empty)."""
    root = Path(root)
    doc = doc or {}
    scans = load_scans(root) if scans is None else scans
    positions = {} if scans is None else scans.position_representatives()

    def position_ids(*scan_ids):
        return tuple(dict.fromkeys(scans.get(scan).position_key for scan in scan_ids if scans is not None and scan in scans))

    def read_input(record, load, default=None):
        if read is not None:
            return read(record, lambda: load(root), default=default)
        return load(root)

    if catalogue is None:
        markers = read_input("markers.json", load_markers)
        matches = read_input("photogrammetry_matches.json", load_matches)
        points = read_input("photogrammetry.json", load_photogrammetry)
    else:
        markers, matches, points = catalogue.markers, catalogue.matches, catalogue.photo
    excluded = read_input("excluded_edges.json", load_edge_exclusions, [])
    photo_exclusions = {}
    if params.photogrammetry_exclude:
        if catalogue is None:
            photo_exclusions = read_input(
                "Photogrammetry exclusions", lambda folder: excluded_photo_points(folder, params.photogrammetry_exclude), {}
            )
        else:
            objects = photo_objects_from_assignments(catalogue.objects)
            photo_exclusions = excluded_points_by_object(objects, params.photogrammetry_exclude)
    rows, seen = _marker_rows(params, doc, scans, positions, position_ids, markers, sticker_pairs(matches))
    rows.extend(_photo_rows(params, doc, seen, position_ids, points, matches, photo_exclusions))
    rows.extend(_overlap_rows(root, params, doc, scans, positions, position_ids, excluded))
    return rows


def _marker_rows(params, doc, scans, positions, position_ids, markers, pairs_by_marker):
    rows = []
    saved = doc.get("observations", [])
    fitted = {row["reading_id"]: row for row in saved if row.get("reading_id")}
    old = {(row["scan"], row["marker"]): row for row in saved if not row.get("reading_id")}
    old_counts = Counter((row["scan"], row["marker"]) for row in saved)
    seen: dict[str, list[str]] = {}
    readings = [(row, observation_owner(scans, row, representatives=positions)) for row in markers or ()]
    storage_counts = Counter(owner.record_key for _, owner in readings)
    fit_counts = Counter((owner.adjustment_scan or owner.storage_scan, row.marker) for row, owner in readings)
    for o, owner in readings:
        if o.use:
            seen.setdefault(o.marker, []).append(o.scan)
        pid = owner.position
        fit_key = (owner.adjustment_scan or owner.storage_scan, o.marker)
        f = fitted.get(o.reading_id, {})
        if not f and fit_counts[fit_key] == old_counts[fit_key] == 1:
            f = old.get(fit_key, {})
        test, p, approximate = _test(f.get("test"))
        if o.kind == "sticker":
            kind, used = "sticker", params.use_stickers
            sigma = f"{params.sticker_sigma_normal_mm:g} / {params.sticker_sigma_tangent_mm:g} (setting)"
        else:
            kind, used = "cone", params.use_cones
            sigma = (f"{o.sigma_mm:g} (file)" if o.sigma_mm is not None else
                     f"{markers.sigma_mm:g} (file default)" if markers.sigma_mm is not None else "— (none)")
        status = "use" if o.use and used else "not used (setting)" if o.use else "left out"
        switchable, note_editable = True, True
        if kind == "sticker":
            # a sticker without its silver-dot point is read as not used whatever the file says: not switched
            # here (Mark measures it); a used sticker's note is not kept by Mark's next export: written only with
            # its use unticked (a sticker set not used keeps its note)
            if not o.has_dot_point() or o.dot_point_error():
                switchable, status = False, "not used: no silver-dot point (Mark: Measure marker points)"
            note_editable = not o.use
        in_doc = bool(f)
        exclusion = owner.exclusion if kind == "cone" else None
        if exclusion:
            status, switchable, note_editable = exclusion.value, False, False
        unassigned = exclusion is ObservationExclusion.UNASSIGNED
        keys = (pid,) if pid else () if unassigned else position_ids(o.scan)
        shown_scans = short_scan(o.scan)
        if kind == "cone":
            if keys and keys[0] and scans is not None:
                members = owner.members if pid else tuple(s.id for s in scans.members(keys[0]))
                shown_scans = ", ".join(members) or "—"
            else:
                shown_scans = "—" if unassigned or (scans is not None and o.scan not in scans) else o.scan
        pair = pairs_by_marker.get(o.marker) if kind == "sticker" else None
        photo = pair.photo if pair else "—" if kind == "sticker" else ""
        if pair and pair.distance_mm is not None:
            photo += f" · {pair.distance_mm:.3g} mm"
        use = bool(o.use and not exclusion)
        key = owner.record_key
        if kind == "cone" and storage_counts[key] > 1:
            key = (*key, o.reading_id)
        rows.append(ObservationViewRow(kind, shown_scans, f"{o.marker} · xyz", sigma, status, key,
                           _um(f.get("residual_mm")), test, p, use=use, switchable=switchable, note=o.note,
                           note_editable=note_editable, differs=bool(doc) and in_doc != bool(use and used), source=o.source,
                           position_ids=keys, photogrammetry=photo, approximate_check=approximate, reading_id=o.reading_id))

    return rows, seen


def _photo_rows(params, doc, seen, position_ids, points, matches, photo_exclusions):
    rows = []
    used_pairs = {p.photo: p for p in (matches.used_pairs() if matches is not None else [])}
    excl_pairs = {p.photo: p for p in (matches.pairs if matches is not None else []) if p.excluded}
    fitted_photo = {p["name"]: p for p in (doc.get("photogrammetry") or {}).get("points", [])}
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
        elif pt.name in photo_exclusions:
            status = f"left out ({photo_exclusions[pt.name]})"
        elif not params.use_photogrammetry:
            status = "not used (setting)"
        else:
            status = "use"
        f = fitted_photo.get(pt.name, {})
        test, p, approximate = _test(f.get("test"))
        excl = excl_pairs.get(pt.name)
        target = f"{pt.name} · xyz" + (f" ↔ {marker or (excl.marker if excl else '')}" if (marker or excl) else "")
        # switched here: its pair with a sticker (used / excluded); a point without a pair, set use: false in the
        # file or from a group left out in the settings cannot be (status says why)
        switchable = pt.use and (pair is not None or excl is not None) and pt.name not in photo_exclusions
        use_now = status == "use" or (status == "not used (setting)")
        note = (excl.note if excl is not None else pair.note if pair is not None else "") or ""
        rows.append(ObservationViewRow("photogrammetry", ", ".join(short_scan(s) for s in scans_of) or "—", target,
                           photo_sigma(pt, points.sigma_mm, params), status, ("photo", pt.name),
                           _um(f.get("residual_mm")), test, p, use=bool(use_now and pt.use and excl is None
                                                                       and pair is not None),
                           switchable=bool(switchable), note=note,
                           differs=bool(doc) and (pt.name in fitted_photo) != (status == "use"),
                           position_ids=position_ids(*scans_of), approximate_check=approximate))

    return rows


def _overlap_rows(root, params, doc, scans, positions, position_ids, exclusions):
    rows = []
    in_doc = {(e["source"], e["target"]): e for e in doc.get("edges", [])}
    left = {e.pair: e for e in exclusions}
    edges = edges_mod.load_edges(root, scans)
    for (a, b), rec in (edges.records.items() if edges is not None else ()):
        if rec.status == "no_overlap":
            continue
        d = in_doc.get((a, b), {})
        test, p, approximate = _test(d.get("test") if d.get("used") else None)
        x = left.get(frozenset((a, b)))
        by_rule = False
        if x is not None:
            status = "left out" + (f" {x.date}" if x.date else "")
        else:
            ok, why = edge_acceptance(rec, params, (), positions=positions)
            if not ok:  # the acceptance rule (blocks, inliers) or ICP's result: not a decision to switch
                status, by_rule = overlap_rule_text(why or str(rec.status)), True
            else:
                status = "use" if params.use_edges else "not used (setting)"
        next_use = x is None and not by_rule and params.use_edges
        chi = f"χ²/dof {d['chi2'] / d['dof']:.2f}" if d.get("dof") else ""
        rows.append(ObservationViewRow("ICP overlap", overlap_observation_label(a, b), "6 degrees of freedom", "—", status, ("overlap", a, b),
                           chi, test, p, use=x is None and not by_rule, switchable=not by_rule,
                           note=x.reason if x is not None else "", note_editable=x is not None,
                           differs=bool(doc) and bool(d.get("used")) != next_use, position_ids=position_ids(a, b),
                           approximate_check=approximate))
    return rows
