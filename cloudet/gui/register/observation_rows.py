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
from cloudet.data.scans import ScanSet, load_scans
from cloudet.register import overlaps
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
    """Name the two scans whose overlap supplies an observation."""
    return f"{short_scan(a)} ↔ {short_scan(b)}"


@dataclass
class ObservationViewRow:
    """Display fields and the saved identity of one Register observation."""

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


def _residual_magnitude(residual) -> str:
    if residual is None:
        return ""
    return f"{float(np.linalg.norm(residual)) * 1e3:.0f} µm"


def _test_details(result: dict | None) -> tuple[str, float | None, bool]:
    if not result:
        return "", None, False
    if "p" not in result:
        reason = {
            RefitState.NOT_CONVERGED: "Check: the adjustment without this observation did not converge.",
            RefitState.UNSOLVABLE: "Check: the adjustment without this observation could not be solved.",
        }.get(result.get("refit_state"), "Check: the remaining observations do not predict this observation.")
        return reason, None, False
    approximate = result.get("exact") is False
    if approximate:
        method = "Approximate Check: linear test with weights kept fixed"
    elif result.get("exact"):
        method = "Check: this observation was left out and the adjustment recalculated"
    else:
        method = "Baarda"
    return f"{method} ({result['dof']} dof)", float(result["p"]), approximate


def photo_sigma(p, file_sigma, params) -> str:
    """Format photogrammetry uncertainty and its source."""
    if p.covariance is not None:
        axis_sigmas = np.sqrt(np.diag(np.asarray(p.covariance, float)))
        sigmas = ("/".join(f"{sigma:.2f}" for sigma in axis_sigmas)
                  if not np.allclose(axis_sigmas, axis_sigmas[0]) else f"{axis_sigmas[0]:g}")
        return sigmas + " (file)"
    if p.sigma_mm is not None:
        return f"{p.sigma_mm:g} (file)"
    if file_sigma is not None:
        return f"{file_sigma:g} (file default)"
    return f"{params.photogrammetry_sigma_mm:g} (setting)"


def sticker_pairs(matches):
    """Index the active photogrammetry pairs by sticker."""
    return {pair.marker: pair for pair in matches.used_pairs()} if matches is not None else {}


@dataclass(frozen=True)
class _ObservationScans:
    """Resolve memberships for all rows against the same scan catalogue."""

    catalogue: ScanSet | None
    representatives: dict[str, str]

    def position_ids(self, *scan_ids):
        """Return distinct position keys in the scans' displayed order."""
        if self.catalogue is None:
            return ()
        return tuple(dict.fromkeys(self.catalogue.get(scan_id).position_key
                                   for scan_id in scan_ids if scan_id in self.catalogue))


def load_observation_rows(root: str | Path, params, doc: dict | None, *, scans=None, read=None, catalogue=None) -> list[ObservationViewRow]:
    """Every observation of the project's inputs as a row; ``doc``: the adjustment whose residuals and tests are
    shown (None: before adjusting, those columns empty)."""
    root = Path(root)
    adjustment = doc or {}
    scans = load_scans(root) if scans is None else scans
    membership = _ObservationScans(scans, scans.position_representatives() if scans is not None else {})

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
    rows, scans_by_marker = _marker_rows(params, adjustment, membership, markers, sticker_pairs(matches))
    rows.extend(_photo_rows(params, adjustment, scans_by_marker, membership, points, matches, photo_exclusions))
    rows.extend(_overlap_rows(root, params, adjustment, membership, excluded))
    return rows


def _matched_marker_residuals(readings, saved):
    """Find each fit by reading ID, or by a scan and marker unique on both sides."""
    fitted = {row["reading_id"]: row for row in saved if row.get("reading_id")}
    fits_without_id = {(row["scan"], row["marker"]): row for row in saved if not row.get("reading_id")}
    saved_counts = Counter((row["scan"], row["marker"]) for row in saved)
    keys = [(owner.adjustment_scan or owner.storage_scan, row.marker) for row, owner in readings]
    fit_counts = Counter(keys)
    results = []
    for (reading, _), key in zip(readings, keys):
        fit = fitted.get(reading.reading_id, {})
        if not fit and fit_counts[key] == saved_counts[key] == 1:
            fit = fits_without_id.get(key, {})
        results.append(fit)
    return results


def _marker_rows(params, adjustment, membership, markers, pairs_by_marker):
    rows = []
    scans_by_marker: dict[str, list[str]] = {}
    scans = membership.catalogue
    readings = [(row, observation_owner(scans, row, representatives=membership.representatives))
                for row in markers or ()]
    storage_counts = Counter(owner.record_key for _, owner in readings)
    fits = _matched_marker_residuals(readings, adjustment.get("observations", []))
    for (reading, owner), fit in zip(readings, fits):
        if reading.use:
            scans_by_marker.setdefault(reading.marker, []).append(reading.scan)
        position_id = owner.position
        test, p_value, approximate = _test_details(fit.get("test"))
        if reading.kind == "sticker":
            kind, used = "sticker", params.use_stickers
            sigma = f"{params.sticker_sigma_normal_mm:g} / {params.sticker_sigma_tangent_mm:g} (setting)"
        else:
            kind, used = "cone", params.use_cones
            sigma = (f"{reading.sigma_mm:g} (file)" if reading.sigma_mm is not None else
                     f"{markers.sigma_mm:g} (file default)" if markers.sigma_mm is not None else "— (none)")
        status = "use" if reading.use and used else "not used (setting)" if reading.use else "left out"
        switchable, note_editable = True, True
        if kind == "sticker":
            # a sticker without its silver-dot point is read as not used whatever the file says: not switched
            # here (Mark measures it); a used sticker's note is not kept by Mark's next export: written only with
            # its use unticked (a sticker set not used keeps its note)
            if not reading.dot_point_status().usable:
                switchable, status = False, "not used: no silver-dot point (Mark: Measure marker points)"
            note_editable = not reading.use
        was_used = bool(fit)
        exclusion = owner.exclusion if kind == "cone" else None
        if exclusion:
            status, switchable, note_editable = exclusion.value, False, False
        unassigned = exclusion is ObservationExclusion.UNASSIGNED
        row_positions = (position_id,) if position_id else () if unassigned else membership.position_ids(reading.scan)
        shown_scans = short_scan(reading.scan)
        if kind == "cone":
            if row_positions and row_positions[0] and scans is not None:
                members = owner.members if position_id else tuple(s.id for s in scans.members(row_positions[0]))
                shown_scans = ", ".join(members) or "—"
            else:
                shown_scans = "—" if unassigned or (scans is not None and reading.scan not in scans) else reading.scan
        pair = pairs_by_marker.get(reading.marker) if kind == "sticker" else None
        photo = pair.photo if pair else "—" if kind == "sticker" else ""
        if pair and pair.distance_mm is not None:
            photo += f" · {pair.distance_mm:.3g} mm"
        use = bool(reading.use and not exclusion)
        key = owner.record_key
        if kind == "cone" and storage_counts[key] > 1:
            key = (*key, reading.reading_id)
        rows.append(ObservationViewRow(
            kind, shown_scans, f"{reading.marker} · xyz", sigma, status, key,
            _residual_magnitude(fit.get("residual_mm")), test, p_value,
            use=use, switchable=switchable, note=reading.note, note_editable=note_editable,
            differs=bool(adjustment) and was_used != bool(use and used), source=reading.source,
            position_ids=row_positions, photogrammetry=photo, approximate_check=approximate, reading_id=reading.reading_id,
        ))

    return rows, scans_by_marker


def _photo_rows(params, adjustment, scans_by_marker, membership, points, matches, photo_exclusions):
    rows = []
    used_pairs = {pair.photo: pair for pair in (matches.used_pairs() if matches is not None else [])}
    excluded_pairs = {pair.photo: pair for pair in (matches.pairs if matches is not None else []) if pair.excluded}
    fitted_photo = {row["name"]: row for row in (adjustment.get("photogrammetry") or {}).get("points", [])}
    for point in points.points if points is not None else ():
        pair = used_pairs.get(point.name)
        marker = pair.marker if pair is not None else None
        source_scans = sorted(set(scans_by_marker.get(marker, [])), key=lambda s: (len(s), s)) if marker else []
        if not point.use:
            status = "left out (use: false)"
        elif point.name in excluded_pairs:
            status = "left out (match excluded)"
        elif pair is None:
            status = "no sticker"
        elif point.name in photo_exclusions:
            status = f"left out ({photo_exclusions[point.name]})"
        elif not params.use_photogrammetry:
            status = "not used (setting)"
        else:
            status = "use"
        fit = fitted_photo.get(point.name, {})
        test, p_value, approximate = _test_details(fit.get("test"))
        excluded_pair = excluded_pairs.get(point.name)
        target = f"{point.name} · xyz"
        if marker or excluded_pair:
            target += f" ↔ {marker or excluded_pair.marker}"
        # switched here: its pair with a sticker (used / excluded); a point without a pair, set use: false in the
        # file or from a group left out in the settings cannot be (status says why)
        switchable = point.use and (pair is not None or excluded_pair is not None) and point.name not in photo_exclusions
        use_now = status == "use" or (status == "not used (setting)")
        note = (excluded_pair.note if excluded_pair is not None else pair.note if pair is not None else "") or ""
        rows.append(ObservationViewRow(
            "photogrammetry", ", ".join(short_scan(scan_id) for scan_id in source_scans) or "—", target,
            photo_sigma(point, points.sigma_mm, params), status, ("photo", point.name),
            _residual_magnitude(fit.get("residual_mm")), test, p_value,
            use=bool(use_now and point.use and excluded_pair is None and pair is not None),
            switchable=bool(switchable), note=note,
            differs=bool(adjustment) and (point.name in fitted_photo) != (status == "use"),
            position_ids=membership.position_ids(*source_scans), approximate_check=approximate,
        ))

    return rows


def _overlap_rows(root, params, adjustment, membership, exclusions):
    rows = []
    saved_fits = {(row["source"], row["target"]): row for row in adjustment.get("edges", [])}
    exclusions_by_pair = {exclusion.pair: exclusion for exclusion in exclusions}
    edges = overlaps.load_edges(root, membership.catalogue)
    for (source, target), record in (edges.records.items() if edges is not None else ()):
        if record.status == "no_overlap":
            continue
        fit = saved_fits.get((source, target), {})
        test, p_value, approximate = _test_details(fit.get("test") if fit.get("used") else None)
        exclusion = exclusions_by_pair.get(frozenset((source, target)))
        by_rule = False
        if exclusion is not None:
            status = "left out" + (f" {exclusion.date}" if exclusion.date else "")
        else:
            accepted, reason = edge_acceptance(record, params, (), positions=membership.representatives)
            if not accepted:  # the acceptance rule (blocks, inliers) or ICP's result: not a decision to switch
                status, by_rule = overlap_rule_text(reason or str(record.status)), True
            else:
                status = "use" if params.use_edges else "not used (setting)"
        next_use = exclusion is None and not by_rule and params.use_edges
        fit_summary = f"χ²/dof {fit['chi2'] / fit['dof']:.2f}" if fit.get("dof") else ""
        rows.append(ObservationViewRow(
            "ICP overlap", overlap_observation_label(source, target), "6 degrees of freedom", "—", status,
            ("overlap", source, target), fit_summary, test, p_value, use=exclusion is None and not by_rule,
            switchable=not by_rule, note=exclusion.reason if exclusion is not None else "", note_editable=exclusion is not None,
            differs=bool(adjustment) and bool(fit.get("used")) != next_use,
            position_ids=membership.position_ids(source, target),
            approximate_check=approximate,
        ))
    return rows
