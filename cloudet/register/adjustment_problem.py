"""Build the unknowns and observations of the joint adjustment."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from cloudet.core.se3 import pose_in_shifted_frames, transform_point
from cloudet.data.markers import DEFAULT_CLASS, STICKER_CLASS
from cloudet.data.scans import ScanSet
from cloudet.register import adjustment_observations as obs_mod
from cloudet.register.adjustment_types import AdjustOptions, SolverState, UndeterminedScans
from cloudet.register.observation_linearization import ObservationKind, class_order


@dataclass
class AdjustmentProblem:
    """Prepared observations, mutable unknowns and the names needed to report the fit."""

    solution: SolverState
    observations: list[ObservationKind]
    scans: list[str]
    fixed_poses: list[str]
    centers: dict[str, np.ndarray | None]
    hops: dict[str, int]
    unknown_names: tuple[list[str], list[str], list[str]]
    class_keys: list[str]
    held_classes: set[str]
    size_without_cone_shifts: int


def prepare_adjustment(scans, markers, edges, *, photogrammetry, options: AdjustOptions) -> AdjustmentProblem:
    """Assemble the enabled scans, their observations and their initial unknowns."""
    enabled, known, fixed = _datum_scans(scans, options.photogrammetry_datum)
    position_of = scans.position_representatives()
    poses = list(dict.fromkeys(position_of.values()))
    fixed_poses = list(dict.fromkeys(position_of[s] for s in fixed))
    between_positions = [edge for edge in edges
                         if position_of.get(edge.source, edge.source) != position_of.get(edge.target, edge.target)]
    observations = obs_mod.build(known, set(enabled), markers=markers, edges=between_positions,
                                 photogrammetry=photogrammetry, default_sigma_mm=options.default_sigma_mm,
                                 photogrammetry_datum=options.photogrammetry_datum)
    sighted = [sighting for observation in observations for sighting in observation.sightings()]
    class_keys = class_order(kind for observation in observations for kind, _, _ in observation.classes())
    parents = {child: parent for observation in observations for child, parent in observation.parents().items()}
    hops = _linked(enabled, fixed_poses, sighted, observations, options.photogrammetry_datum, position_of)

    centers_xyz = _centers(enabled, sighted, options.centers)
    if options.origin is None:
        known_centers = [center for center in centers_xyz.values() if center is not None]
        origin = np.mean(known_centers, axis=0) if known_centers else np.zeros(3)
    else:
        origin = np.asarray(options.origin, dtype=np.float64)
    free, pose_col, marker_names, marker_col, size, extra_names = _unknowns(poses, fixed_poses, sighted, observations, origin)
    scan_col = {s: pose_col[p] for s, p in position_of.items() if p in pose_col}
    initial_transforms = None if options.photogrammetry_datum else options.initial_transforms
    transforms = _starting_poses(enabled, free, origin, initial_transforms, position_of)
    marker_points = _starting_marker_points(marker_names, sighted, transforms, origin)

    shift_columns = {}
    if options.cone_position_shifts:
        eligible = set(options.shift_positions) if options.shift_positions is not None else _cone_shift_positions(observations, position_of)
        shift_columns = {p: size + 3 * i for i, p in enumerate(p for p in poses if p in eligible)}
        extra_names += [f"{p} cone shift {axis}" for p in shift_columns for axis in "xyz"]

    scales, held = _class_weights(
        class_keys, parents, options.fixed_variance, options.initial_weights, options.variance_components,
    )
    solution = SolverState(origin, transforms, marker_points, scan_col, marker_col, scales,
                                size + 3 * len(shift_columns), position_of=position_of,
                                cone_shift_columns=shift_columns,
                                cone_shifts={position: np.zeros(3) for position in shift_columns})
    return AdjustmentProblem(solution, observations, enabled, fixed_poses, centers_xyz, hops,
                             (free, marker_names, extra_names), class_keys, held, size)


def _class_weights(class_keys, parents, fixed_variance, initial_weights, variance_components):
    held = {kind for kind in class_keys if kind in fixed_variance or parents.get(kind) in fixed_variance}
    scales = {kind: float((initial_weights or {}).get(kind, 1.0)) if variance_components and kind not in held else 1.0
              for kind in class_keys}
    return scales, held


def _cone_shift_positions(observations, position_of):
    cones, stickers, photo = {}, {}, set()
    tied = set()
    for ob in observations:
        if isinstance(ob, obs_mod.MarkerObservation):
            table = cones if ob.kind == DEFAULT_CLASS else stickers if ob.kind == STICKER_CLASS else None
            if table is not None:
                table.setdefault(ob.marker, set()).add(position_of[ob.scan])
        elif isinstance(ob, obs_mod.EdgeObservation):
            tied.update((position_of[ob.source], position_of[ob.target]))
        elif isinstance(ob, obs_mod.PhotogrammetryObservations):
            photo.update(ob.markers)
    for name, positions in stickers.items():
        if len(positions) > 1 or name in photo:
            tied.update(positions)
    return {p for p in tied if sum(p in group for group in cones.values() if len(group) > 1) >= 6}


def _datum_scans(scans: ScanSet, photogrammetry_datum: bool) -> tuple[list[str], set[str], list[str]]:
    """The enabled scans, every scan's id, and the fixed scans (none when the photogrammetry holds the
    frame: an observation holds it, which ``build`` checks)."""
    enabled = [s.id for s in scans.enabled()]
    known = {s.id for s in scans.scans}
    fixed = [s.id for s in scans.enabled() if s.fixed]
    if not enabled:
        raise ValueError("no enabled scans")
    if photogrammetry_datum:
        fixed = []
    elif not fixed:
        raise ValueError("no enabled scan is fixed; the reference frame is undefined")
    return enabled, known, fixed


def _linked(enabled, fixed, sighted, observations, photogrammetry_datum: bool, position_of) -> dict[str, int]:
    """Each scan's hops to the datum (a fixed scan, or the photogrammetry); raises when one is not linked."""
    by_marker: dict[str, set[str]] = {}
    for s, m, _x in sighted:
        by_marker.setdefault(m, set()).add(position_of[s])
    hops = _hops(list(dict.fromkeys(position_of.values())), fixed, by_marker, observations,
                 from_photo=photogrammetry_datum, position_of=position_of)
    unlinked = [s for s in enabled if position_of[s] not in hops]
    if unlinked:
        to = "the photogrammetry" if photogrammetry_datum else "a fixed scan"
        raise UndeterminedScans(f"scans not linked to {to}: {', '.join(unlinked)}", unlinked)
    return {s: hops[position_of[s]] for s in enabled}


def _unknowns(enabled, fixed, sighted, observations, o):
    """The unknowns' columns: each free scan's twist (6), each marker's position (3), then each kind's
    own (the photogrammetry's similarity). Returns (free scans, scan columns, marker names, marker
    columns, width, the kinds' unknowns' names)."""
    free = [s for s in enabled if s not in set(fixed)]
    scan_col = {s: 6 * i for i, s in enumerate(free)}
    marker_names = list(dict.fromkeys(m for _, m, _ in sighted))
    marker_col = {m: 6 * len(free) + 3 * i for i, m in enumerate(marker_names)}
    n = 6 * len(free) + 3 * len(marker_names)
    extra_names = []
    for ob in observations:
        ob.start(o, n)
        n += ob.extra_width()
        extra_names += ob.extra_names()
    return free, scan_col, marker_names, marker_col, n, extra_names


def _starting_poses(enabled, free, origin, initial_transforms, position_of):
    """Initialize each position's pose in the shifted coordinate frames."""
    transforms = {scan: np.eye(4) for scan in enabled}
    if initial_transforms is not None:
        for scan in free:
            if scan in initial_transforms:
                initial = np.asarray(initial_transforms[scan], dtype=np.float64)
                transforms[scan] = pose_in_shifted_frames(initial, origin)
    transforms.update({scan: transforms[position] for scan, position in position_of.items() if scan != position})
    return transforms


def _starting_marker_points(marker_names, sighted, transforms, origin):
    """Average each marker's observations in the common shifted frame."""
    return {
        marker: np.mean([
            transform_point(transforms[scan], xyz - origin)
            for scan, name, xyz in sighted if name == marker
        ], axis=0)
        for marker in marker_names
    }


def _hops(enabled, fixed, by_marker, observations, *, from_photo: bool = False, position_of=None) -> dict[str, int]:
    """Links from the reference to each scan: scans seeing one marker are linked, and so are the scans
    an observation ties (an edge's two, the photogrammetry's sticker scans)."""
    adj: dict[str, set[str]] = {s: set() for s in enabled}
    groups = list(by_marker.values())
    for ob in observations:
        groups += [{position_of.get(s, s) if position_of else s for s in group} for group in ob.ties(by_marker)]
    for group in groups:
        for a in group:
            adj[a] |= group - {a}
    hops = {s: 0 for s in fixed}
    if from_photo:  # the photogrammetry frame: the scans an observation anchors to it are one link from it
        anchored = set().union(*(ob.datum_scans(by_marker) for ob in observations)) if observations else set()
        hops = {s: 1 for s in enabled if s in anchored}
    q = deque(hops)
    while q:
        a = q.popleft()
        for b in adj[a]:
            if b not in hops:
                hops[b] = hops[a] + 1
                q.append(b)
    return hops


def _centers(enabled, sighted, centers) -> dict[str, np.ndarray | None]:
    out: dict[str, np.ndarray | None] = {}
    for s in enabled:
        if centers is not None and s in centers:
            out[s] = np.asarray(centers[s], dtype=np.float64)
            continue
        pts = [x for ss, _, x in sighted if ss == s]
        out[s] = np.mean(pts, axis=0) if pts else None
    return out
