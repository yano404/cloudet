"""Check what the next adjustment can determine without saving a solution."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cloudet.core.text import counted
from cloudet.data.settings import RegistrationParams
from cloudet.register.adjustment_types import UndeterminedScans
from cloudet.register.adjustment_inputs import adjustment_inputs
from cloudet.register.constants import OVERLAP_MIN_SHARE
from cloudet.register.overlap_cache import read_overlap_points
from cloudet.register.overlap_faces import directions
from cloudet.register.overlap_review import shared_overlap_faces
from cloudet.data.markers import STICKER_CLASS

MIN_SHARE_TEXT = f"{100 * OVERLAP_MIN_SHARE:g} %"

__all__ = ["OverlapHold", "PreCheck", "ScanTies", "axis_text", "changes", "cone_text", "precheck"]

def axis_text(direction) -> str:
    """A direction as its axis when it is near one (X, -Y, …), else its components."""
    direction = np.asarray(direction, float)
    length = float(np.linalg.norm(direction))
    if length == 0:
        return "—"
    unit_direction = direction / length
    dominant_axis = int(np.argmax(np.abs(unit_direction)))
    if abs(unit_direction[dominant_axis]) > 0.9:
        return "XYZ"[dominant_axis]
    return "(" + ", ".join(f"{value:+.2f}" for value in unit_direction) + ")"


@dataclass
class ScanTies:
    scan: str
    world: str  # "the reference (fixed)" | "directly · photogrammetry (n stickers)" | "via scan_x (k hops)" | "not tied"
    links: dict = field(default_factory=dict)  # kind -> sorted other scans
    hops: int | None = None
    t_std_um: float | None = None  # largest translation 1σ at the scan's centre (None: the fixed scan)
    t_dir: str = ""
    r_std_urad: float | None = None
    cones: list = field(default_factory=list)  # (cone, the other scans observing it)
    overlaps: list = field(default_factory=list)  # the other scan of each overlap used
    left_out: list = field(default_factory=list)  # the other scan of each overlap left out by a decision
    position: str = ""
    members: tuple = ()

    def links_text(self) -> str:
        """What links it to other scans: the cones (IDs and the scans they are shared with), the overlaps (and
        those left out), the scans the photogrammetry ties it to. Stickers shared are not listed."""
        parts = [("cones " + cone_text(self.cones)) if self.cones else "no cone"]
        if self.overlaps:
            parts.append(("overlap " if len(self.overlaps) == 1 else "overlaps ")
                         + ", ".join(_pair(self.scan, o) for o in self.overlaps))
        else:
            parts.append("no overlap")
        parts += [f"overlap {_pair(self.scan, o)} left out" for o in self.left_out]
        photo_partners = self.links.get("photogrammetry")
        if photo_partners:
            parts.append("photogrammetry with " + (", ".join(_short(scan) for scan in photo_partners)
                                                  if len(photo_partners) <= 4 else f"{len(photo_partners)} scans"))
        return " · ".join(parts)


def _short(s: str) -> str:
    return s.replace("scan_", "")


def scan_order(s: str):
    """By the number, then the letters: scan_1a, scan_1b, scan_2, …, scan_14."""
    match = re.match(r"^(.*?)(\d+)(\D*)$", s)
    return (match.group(1), int(match.group(2)), match.group(3)) if match else (s, -1, "")


def _pair(a: str, b: str) -> str:
    a, b = sorted((a, b), key=scan_order)
    return f"{_short(a)}–{_short(b)}"


def cone_text(cones) -> str:
    """Cones as runs of IDs with the scans they are shared with: "T16–T18 (3), T19 (5, 6)"."""
    by_partner: dict[tuple, list[str]] = {}
    for name, partners in cones:
        by_partner.setdefault(tuple(partners), []).append(name)

    def marker_order(name):
        match = re.match(r"^(.*?)(\d+)$", name)
        return (match.group(1), int(match.group(2))) if match else (name, -1)

    descriptions = []
    for partners, names in sorted(by_partner.items(), key=lambda group: marker_order(min(group[1], key=marker_order))):
        names = sorted(names, key=marker_order)
        runs, current = [], [names[0]]
        for name in names[1:]:
            previous_prefix, previous_number = marker_order(current[-1])
            prefix, number = marker_order(name)
            if previous_prefix == prefix and previous_number >= 0 and number == previous_number + 1:
                current.append(name)
            else:
                runs.append(current)
                current = [name]
        runs.append(current)
        ids = ", ".join(run[0] if len(run) == 1 else f"{run[0]}–{run[-1]}" for run in runs)
        descriptions.append(f"{ids} ({', '.join(_short(scan) for scan in partners)})")
    return ", ".join(descriptions)


@dataclass
class OverlapHold:
    source: str
    target: str
    sigmas_um: tuple  # translation 1σ along its three principal directions, smallest first
    faces: list = field(default_factory=list)  # (label, normal hint, share of the overlap's points)
    holds: list = field(default_factory=list)  # (face label, 1σ along its normal, µm)
    weakest: tuple = ("", 0.0)  # (where, 1σ µm)
    why_no_faces: str = ""
    needs_compute: bool = False

    def text(self) -> str:
        """By the faces it rests on: what it holds, where it is weakest (1σ as weighted; no mark)."""
        def um(v):
            return "∞ (not held)" if v == float("inf") else f"{v:.0f} µm"

        if not self.holds:
            curved = f" (faces: {', '.join(f'{lb} {h}, {sh:.0%}' for lb, h, sh in self.faces)})" if self.faces else ""
            directions = f"{self.weakest[0]} (1σ {um(self.weakest[1])}) · 1σ along its three directions "
            directions += " / ".join(um(s) for s in self.sigmas_um)
            if self.needs_compute:
                return f"Weakest direction: {directions}"
            reason = self.why_no_faces or "No plane or cylinder found"
            return f"{reason}{curved} · weakest {directions}"
        if len(self.holds) == 1:  # it holds one direction (one plane or parallel planes) or across one cylinder
            name, sg, kind = self.holds[0]
            members = [r for r in self.faces if r[0].split()[-1] in name.split()[-1].split("·")]
            share = sum(r[2] for r in members)
            hint = members[0][1] if members else ""
            if kind == "cylinder":
                return f"1 cylinder ({hint.replace('cylinder ', '')}, {share:.0%} of the ICP's points): holds across it (1σ {um(sg)})"
            return (f"1 face ({hint.replace('plane ', '')}" + (f", {len(members)} parallel planes" if len(members) > 1 else "")
                    + f", {share:.0%} of the ICP's points): holds its normal (1σ {um(sg)})")
        faces = ", ".join(f"{lb} {hint}, {share:.0%}" for lb, hint, share in self.faces)
        holds = ", ".join((f"normal of {lb}" if kind == "plane" else f"across {lb}") + f" (1σ {um(sg)})"
                          for lb, sg, kind in self.holds)
        return f"holds: {holds} · weakest: {self.weakest[0]} (1σ {um(self.weakest[1])}) · faces (of the ICP's points): {faces}"


@dataclass
class PreCheck:
    ok: bool
    reason: str  # why Adjust is stopped ("" when ok)
    scans: list = field(default_factory=list)  # ScanTies, largest 1σ first
    overlaps: list = field(default_factory=list)  # OverlapHold
    undetermined: tuple = ()
    reference: str = ""
    weights: dict = field(default_factory=dict)  # the weight scales the 1σ were computed with
    cone_shift_positions: tuple[str, ...] = ()
    scan_centres: dict = field(default_factory=dict)  # ICP cloud centres in the scan's own axes
    transforms: dict = field(default_factory=dict)  # Preliminary poses, before a solution has been saved

    def largest(self, k: int = 3) -> list:
        """Return the entries with the largest estimated centre uncertainties."""
        return [entry for entry in self.scans if entry.t_std_um is not None][:k]

    def summary(self) -> str:
        """Summarize whether Adjust can run and the largest estimated uncertainty."""
        if not self.ok:
            return f"Pre-check: not determined — {self.reason}"
        top = self.largest(1)
        unit = "device positions" if any(entry.position for entry in self.scans) else "scans"
        return (f"Pre-check: all {len(self.scans)} {unit} determined"
                + (f" · largest 1σ {top[0].position or top[0].scan} {top[0].t_std_um:.0f} µm" if top else ""))


def _scan_groups_by_marker(markers, representatives) -> dict[str, dict[str, set[str]]]:
    """Group each measured marker by its kind, name and enabled representative scans."""
    groups: dict[str, dict[str, set[str]]] = {"cones": {}, "stickers": {}}
    for observation in markers.observations if markers is not None else ():
        if not observation.use or observation.scan not in representatives:
            continue
        kind = "stickers" if observation.kind == STICKER_CLASS else "cones"
        groups[kind].setdefault(observation.marker, set()).add(representatives[observation.scan])
    return groups


def _links(inputs, representatives, marker_groups) -> dict:
    """Describe the observation kinds that connect each pair of representative scans."""
    enabled = set(representatives.values())
    links: dict[str, dict[str, set]] = {scan: {} for scan in enabled}
    for kind, groups in marker_groups.items():
        for scans in groups.values():
            for scan in scans:
                if peers := scans - {scan}:
                    links[scan].setdefault(kind, set()).update(peers)
    for overlap in inputs.edges:
        source, target = representatives.get(overlap.source), representatives.get(overlap.target)
        if source in links and target in links and source != target:
            links[source].setdefault("overlaps", set()).add(target)
            links[target].setdefault("overlaps", set()).add(source)
    photo = inputs.photogrammetry
    if photo is not None and photo.markers:
        sticker_scans = marker_groups["stickers"]
        tied = set().union(*(sticker_scans.get(marker, set()) for marker in photo.markers)) & enabled
        for scan in tied:
            if peers := tied - {scan}:
                links[scan].setdefault("photogrammetry", set()).update(peers)
    return links


def _photo_sticker_counts(photogrammetry, sticker_groups) -> dict:
    """Count stickers in each scan that are paired to a photogrammetry point in use."""
    if photogrammetry is None:
        return {}
    paired_markers = set(photogrammetry.markers)
    counts = {}
    for marker, member_scans in sticker_groups.items():
        if marker in paired_markers:
            for scan in member_scans:
                counts[scan] = counts.get(scan, 0) + 1
    return counts


def _shared_cones(cone_groups) -> dict:
    """List each scan's cones together with the other scans observing them."""
    cones: dict[str, list] = {}
    for name, scans in cone_groups.items():
        for scan in scans:
            if peers := scans - {scan}:
                cones.setdefault(scan, []).append((name, sorted(peers, key=scan_order)))
    return cones


def _faces_for(root, inp, params, face_cache, cancelled=None):
    """Read the same faces as Positions, allowing the network check to finish without them."""
    clouds = {}

    def read_cloud(scan, files):
        if files not in clouds:
            clouds[files] = read_overlap_points(root, scan, params.voxel_mm, should_stop=cancelled)
        return clouds[files]

    out = {}
    for edge in inp.edges:
        pair = (edge.source, edge.target)
        if cancelled is not None and cancelled():
            out[pair] = (None, "Not checked (closing)", False)
            continue
        try:
            result = shared_overlap_faces(root, params, inp.scans, edge, face_cache, cloud_read=read_cloud)
        except Exception as error:  # Review geometry is informative and cannot stop the network check.
            out[pair] = (None, f"Could not find the overlap shapes ({error})", False)
        else:
            why = result.why
            if result.has_thinned_clouds and not result.found.faces:
                why = "No common planar patch: the overlap rests on curved or small surfaces"
            out[pair] = (result.found if result.has_thinned_clouds else None, why, result.needs_compute)
    return out


def precheck(root: str | Path, params: RegistrationParams, *, exclude_edges=None,
             face_cache: dict | None = None, cancelled=None) -> PreCheck:
    """Test the next Adjust's network without saving a solution.

    Reuse overlap surfaces from ``face_cache`` when the ICP result is unchanged.
    """
    try:
        inputs = adjustment_inputs(root, params, exclude_edges=exclude_edges, require_overlaps=True)
    except (OSError, ValueError) as error:
        return PreCheck(False, str(error))
    representatives = inputs.scans.position_representatives()
    marker_groups = _scan_groups_by_marker(inputs.markers, representatives)
    links = _links(inputs, representatives, marker_groups)
    photo_sticker_counts = _photo_sticker_counts(inputs.photogrammetry, marker_groups["stickers"])
    cones = _shared_cones(marker_groups["cones"])
    used_overlaps, excluded_overlaps = _overlap_ties(inputs, representatives)
    photo_datum = inputs.photogrammetry_datum
    reference = ("photogrammetry (world)" if photo_datum
                 else next((f"{scan.id} fixed" for scan in inputs.scans.enabled() if scan.fixed), "?"))

    def describe_ties(scan, world, **uncertainty):
        return ScanTies(
            scan, world, {kind: sorted(others) for kind, others in links.get(scan, {}).items()},
            cones=cones.get(scan, []),
            overlaps=sorted(used_overlaps.get(scan, []), key=scan_order),
            left_out=sorted(excluded_overlaps.get(scan, []), key=scan_order),
            position=inputs.scans.position_name(inputs.scans.get(scan).position_key),
            members=tuple(member for member, representative in representatives.items() if representative == scan),
            **uncertainty,
        )

    try:
        # Prior weights let the check show lost support without reweighting the other observations.
        adjustment = inputs.adjust(params, options=replace(inputs.options(params), variance_components=False))
    except UndeterminedScans as error:
        rows = [describe_ties(scan, "not tied" if scan in error.scans else "?")
                for scan in dict.fromkeys(representatives.values())]
        return PreCheck(False, str(error), rows, [], tuple(error.scans), reference)
    except ValueError as error:
        return PreCheck(False, str(error), reference=reference)
    hops = {scan: result.hops for scan, result in adjustment.scans.items()}
    rows = []
    reference_hops = 1 if photo_datum else 0
    for scan, result in adjustment.scans.items():
        if representatives[scan] != scan:
            continue
        if result.fixed and not photo_datum:
            world = "the reference (fixed)"
        elif photo_datum and hops[scan] == reference_hops:
            world = f"directly · photogrammetry ({counted(photo_sticker_counts.get(scan, 0), 'sticker')})"
        else:
            nearer_scans = sorted(other for peers in links.get(scan, {}).values() for other in peers
                                  if hops.get(other) == hops[scan] - 1)
            hops_to_reference = hops[scan] - reference_hops
            world = f"via {nearer_scans[0]}" if nearer_scans else "via other scans"
            if hops_to_reference > 1:
                world += f" ({hops_to_reference} hops)"
        rows.append(describe_ties(
            scan, world, hops=hops[scan],
            t_std_um=None if result.fixed and not photo_datum else result.translation_std_max_mm * 1e3,
            t_dir=axis_text(result.translation_weak_direction),
            r_std_urad=result.rotation_std_max_rad * 1e6,
        ))
    rows.sort(key=lambda row: (row.t_std_um is None, -(row.t_std_um or 0.0)))
    weights = {kind: stats.weight_scale for kind, stats in adjustment.classes.items()}
    faces = _faces_for(root, inputs, params, face_cache, cancelled)
    holds = _describe_overlap_holds(inputs.edges, faces, weights.get("edges", 1.0), adjustment.transforms)
    cone_shift_positions = tuple(shift["position"] for shift in adjustment.cone_shifts.values())
    return PreCheck(True, "", rows, holds, (), reference, weights, cone_shift_positions,
                    scan_centres=inputs.centers or {}, transforms=adjustment.transforms)


def _overlap_ties(inputs, representatives):
    """Group accepted overlaps and manual exclusions by device position."""
    used = {}
    for edge in inputs.edges:
        source = representatives.get(edge.source)
        target = representatives.get(edge.target)
        if source is not None and target is not None:
            used.setdefault(source, set()).add(target)
            used.setdefault(target, set()).add(source)
    left = {}
    for exclusion in inputs.edge_exclusions:
        source, target = (representatives.get(scan, scan) for scan in sorted(exclusion.scans))
        if source != target:
            left.setdefault(source, set()).add(target)
            left.setdefault(target, set()).add(source)
    return used, left


def _describe_overlap_holds(edges, faces, weight, transforms):
    """Summarize the directions supported by each overlap's surfaces."""
    holds = []
    for edge in edges:
        found, reason, needs_compute = faces[(edge.source, edge.target)]
        held = directions(edge.information, weight, found if found is not None else [],
                          to_world=transforms.get(edge.target))
        if found is not None and found.faces and not held["faces"]:
            reason = f"Its faces hold less than {MIN_SHARE_TEXT} of the ICP's points each"
        holds.append(OverlapHold(edge.source, edge.target, held["sigmas_um"], held["faces"],
                                held["holds"], held["weakest"], reason, needs_compute))
    return holds


def changes(before: PreCheck | None, now: PreCheck) -> dict:
    """scan -> "176 → 240" where its 1σ moved since the Pre-check before (by 1 µm or more), "new" for a scan it did
    not have (a scan gone is not a row of this one). What switching a use did to which scan, and how much."""
    if before is None or not before.ok or not now.ok:
        return {}
    previous_values = {entry.scan: entry.t_std_um for entry in before.scans}
    descriptions = {}
    for entry in now.scans:
        if entry.scan not in previous_values:
            descriptions[entry.scan] = "new"
            continue
        previous_value = previous_values[entry.scan]
        if entry.t_std_um is not None and previous_value is not None and abs(entry.t_std_um - previous_value) >= 1.0:
            descriptions[entry.scan] = f"{previous_value:.0f} → {entry.t_std_um:.0f}"
    return descriptions
