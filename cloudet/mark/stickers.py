"""Photogrammetry stickers fitted in Cloudet as marker observations.

Each scan has its own Cloudet project (one point cloud, ``planes/*.json``);
sticker circles are fitted there as circular features (plane plane → u–v
map → Fit marker on a rim selection or from a click (rim fits), or Detect on face;
Φ = sticker diameter). A circle's name is the marker label: the same sticker
should get the same name in every scan.

:func:`circles_from_docs` reads the circles of one scan's plane documents into
plain :class:`StickerCircle` records (no project paths);
:func:`merge_stickers` puts the records of several scans into a
:class:`MarkerSet` (class ``sticker``), naming unnamed circles by position.

A sticker's marker point is the **top of its silver dot**, the point
photogrammetry measures (it does not correct for the target's thickness):
the fitted centre on the local face around the sticker plus the dot's
measured height above that face (:func:`marker_point`, measured by
:func:`measure_marker_point` into the circle's ``dot`` record). A circle
without it is not exported (:func:`dot_warnings` says why).

Matching by position assumes the scans' exported frames already agree to a
few mm (true for clouds exported in the survey's world frame); circles of
different scans closer than ``match_mm`` are the same sticker.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Callable, Iterable

import numpy as np

from cloudet.data.marker_types import circle_key, marker_point
from cloudet.data.sticker_correspondence import StickerPoint, correspond_stickers
from cloudet.mark.constants import FEW_DOT_POINTS, MATCH_MM, RIM_MAX_MOVE_MM
from cloudet.data.constants import STICKER_CENTRE_WARNING_MM as DETECT_DISAGREE_MM
from cloudet.data.markers import STICKER_CLASS, MarkerSet, Observation

__all__ = [
    "RIM_MAX_MOVE_MM",
    "RimRefit",
    "measure_scan_markers",
    "rim_circle_entry",
    "rim_fit_from_detect",
    "with_rim_quality",
    "rim_check_warnings",
    "rim_check",
    "SPARSE_LINES_WARNING",
    "RING_OUTLIERS_WARNING",
    "NO_DETECT_WARNING",
    "DETECT_DISAGREE_WARNING",
    "DETECT_DISAGREE_MM",
    "FEW_DOT_POINTS",
    "FEW_DOT_WARNING",
    "MATCH_MM",
    "NO_DOT_WARNING",
    "NO_FACE_WARNING",
    "NOT_MEASURED_WARNING",
    "PARTIAL_RING_WARNING",
    "RIM_FINISH_FAILED_WARNING",
    "RIM_FIT_REASONS",
    "ROUGH_FACE_WARNING",
    "StickerCircle",
    "TILTED_FACE_WARNING",
    "StickerMerge",
    "circles_from_docs",
    "dot_warnings",
    "height_normal",
    "is_marker_circle",
    "detect_marker_point",
    "measure_marker_point",
    "merge_stickers",
    "select_features",
]


# More of the ring off its plane than this: a step or another part next to the sticker.
# Rim fits: the rim centre and an independent one (Detect's step classification
# on the same points) further apart than this are warned. The in-face position
# of a sticker shifts by 0.2-0.4 mm between scans (how the laser sees the step
# edge), so less is not a sign of a bad fit.
# A gap between scan lines wider than this within R of the centre: the
# position across the lines is poorly measured.


# Reasons of a rim fit (Fit marker on a selection, or from a click): precise.


from cloudet.mark.sticker_measurements import (
    DETECT_DISAGREE_WARNING,
    FEW_DOT_WARNING,
    NOT_MEASURED_WARNING,
    NO_DETECT_WARNING,
    NO_DOT_WARNING,
    NO_FACE_WARNING,
    PARTIAL_RING_WARNING,
    RIM_FINISH_FAILED_WARNING,
    RIM_FIT_REASONS,
    RING_OUTLIERS_WARNING,
    ROUGH_FACE_WARNING,
    RimRefit,
    SPARSE_LINES_WARNING,
    TILTED_FACE_WARNING,
    detect_marker_point,
    dot_warnings,
    height_normal,
    measure_marker_point,
    measure_scan_markers,
    rim_check,
    rim_check_warnings,
    rim_circle_entry,
    rim_fit_from_detect,
    with_rim_quality,
)


@dataclass(frozen=True)
class StickerCircle:
    """One fitted marker circle of one scan; ``name`` is ``None`` when unnamed."""

    scan: str
    name: str | None
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    offset_mm: float | None  # h_dot
    fit_sigma_mm: float | None
    source: str  # "<plane name>/cir<index>"
    face_xyz: tuple[float, float, float] | None = None
    offset_n: int | None = None
    offset_sigma_mm: float | None = None
    center_detect: tuple[float, float, float] | None = None  # the marker point with Detect's centre
    plane_id: int | None = None
    circle_index: int | None = None
    diameter_mm: float | None = None
    merge_source: str | None = ""


@dataclass
class StickerMerge:
    markers: MarkerSet
    rows: list[dict] = field(default_factory=list)  # one per sticker: name, scans, spread_mm, auto
    # what changes the export or can break the adjustment (asked before export)
    warnings: list[str] = field(default_factory=list)
    by_circle: dict[tuple[str, int, int], Observation] = field(default_factory=dict)
    # what each row's Status says too (quality warnings): counted, not asked about
    notes: list[str] = field(default_factory=list)
    replaced_scans: frozenset[str] = frozenset()  # scans whose stickers this export replaces
    displaced_names: tuple = ()  # (scan, prior name) without the same current sticker name
    changed_slots: tuple = ()  # (scan, prior name, new name) of the same fit slot
    pair_changes: tuple[str, ...] = ()
    previous_observations: MarkerSet | None = field(default=None, repr=False)


def _kept_unused(observation: Observation) -> bool:
    """Set not used by a decision about this measurement, not because its file
    is older or its fields disagree (those are replaced by the export)."""
    return observation.kind == STICKER_CLASS and not observation.use and observation.dot_point_status().usable


def circles_from_docs(
    docs: list[dict],
    scan: str,
    *,
    select: Callable[[dict], bool] | None = None,
) -> list[StickerCircle]:
    """The circles of a scan's plane documents, as sticker circles of ``scan``.

    ``select(circle_json)`` keeps only the circles used for registration
    (default: all); see :func:`select_features`. Names given automatically in
    Cloudet (``name_auto``, e.g. S001 from feature detection) are per project,
    so they are dropped here and matched by position instead. ``docs`` need ``name`` (or ``plane_id``) and ``fit.circles`` as saved in
    ``planes/plane_*.json``. ``center`` is the :func:`marker_point`; circles
    without one are left out.
    """
    circles = []
    for plane_document in docs:
        plane_id = int(plane_document["plane_id"])
        plane_name = str(plane_document.get("name", f"p{plane_id}"))
        for circle in (plane_document.get("fit") or {}).get("circles") or []:
            if select is not None and not select(circle):
                continue
            dot_center = marker_point(circle)
            if dot_center is None:
                continue
            name = circle.get("name")
            name = name.strip() if isinstance(name, str) and name.strip() else None
            circle_index = int(circle.get("circle_index", 0))
            label = f"{plane_name}/cir{circle_index}"
            if circle.get("name_auto"):
                name = None
            dot = circle["dot"]
            circles.append(
                StickerCircle(
                    scan=scan,
                    name=name,
                    center=dot_center,
                    normal=tuple(float(x) for x in dot["normal"]),
                    offset_mm=float(dot["height_mm"]),
                    fit_sigma_mm=_opt_float(circle.get("center_sigma_mm")),
                    source=label,
                    face_xyz=tuple(float(x) for x in dot["face_xyz"]),
                    offset_n=int(dot["n_dot"]),
                    offset_sigma_mm=_opt_float(dot.get("height_sigma_mm")),
                    center_detect=detect_marker_point(circle),
                    plane_id=plane_id,
                    circle_index=circle_index,
                    diameter_mm=_opt_float(circle.get("diameter_mm")),
                    merge_source=circle.get("merge_source", ""),
                )
            )
    return circles


def is_marker_circle(c: dict) -> bool:
    """A circle fitted as a marker (Fit marker on a rim, Detect on face), not
    any other circle of the scan."""
    return "circular_feature" in (c.get("reasons") or [])


def select_features(
    diameter_mm: float | None = None,
    *,
    tol_mm: float = 0.05,
    include_warned: bool = False,
) -> Callable[[dict], bool]:
    """Selector for circles from circular-feature fits (optionally of one Φ).

    Circles with quality warnings are skipped unless ``include_warned``.
    """

    def keep(c: dict) -> bool:
        if not is_marker_circle(c):
            return False
        if not include_warned and c.get("status") not in (None, "ok"):
            return False
        if diameter_mm is not None and abs(float(c.get("diameter_mm", 0.0)) - diameter_mm) > tol_mm:
            return False
        return True

    return keep


def _opt_float(v) -> float | None:
    return None if v is None else float(v)


def _previous_names(
    circles: list[StickerCircle],
    names: list[str | None],
    previous_names: list[str | None],
    centers: np.ndarray,
    match_mm: float,
) -> list[str | None]:
    """Keep confirmed names, sharing one name for a sticker seen in several scans."""
    out = [name if name is not None else old for name, old in zip(names, previous_names)]
    for i in [i for i in range(len(circles)) if names[i] is None and out[i] is not None]:
        near = [j for j in range(len(circles)) if circles[j].scan != circles[i].scan
                and out[j] is not None and np.linalg.norm(centers[j] - centers[i]) <= match_mm]
        by_hand = sorted({names[j] for j in near if names[j] is not None})
        others = by_hand or sorted({out[j] for j in near} | {out[i]})
        if others and others[0] != out[i]:
            out[i] = others[0]
    return out


def merge_stickers(
    circles: list[StickerCircle],
    existing: MarkerSet | None = None,
    *,
    sigma_mm: float = 0.05,
    match_mm: float = MATCH_MM,
    warn_mm: float = 15.0,
    prefix: str = "S",
    scans: Iterable[str] | None = None,
    apply_sigma: bool = False,
) -> StickerMerge:
    """Replace sticker observations for the scans being exported.

    Explicit names take precedence, then matching previous observations,
    then nearby circles in other scans. Keep exclusions for matching points
    and report ambiguous matches, name changes, and dropped exclusions.
    Pass ``scans`` to replace observations even for scans with no circles.
    Keep a matching measurement's saved sigma unless applying the export setting.
    """
    replaced = {c.scan for c in circles} | set(scans or ())
    kept = [] if existing is None else [
        o for o in existing.observations if not (o.kind == STICKER_CLASS and o.scan in replaced)
    ]
    explicit = {c.name for c in circles if c.name}
    previous = [] if existing is None else [
        o for o in existing.observations if o.kind == STICKER_CLASS and o.scan in replaced
    ]
    # A name once written is not given to another sticker (photogrammetry
    # pairs and decisions refer to it), even when its circles are gone.
    retired = () if existing is None else existing.retired_stickers
    used_names = explicit | {row.marker for row in (*kept, *previous, *retired)}
    warnings: list[str] = []

    names: list[str | None] = [c.name for c in circles]
    auto = [n is None for n in names]
    centers = np.array([c.center for c in circles], dtype=np.float64).reshape(-1, 3)
    points = [_sticker_point(circle) for circle in circles]
    matches = correspond_stickers([StickerPoint(o.scan, o.xyz, o.circle_key, saved_name=o.marker)
                                    for o in previous], points)
    inherited = {index: previous[old] for index, old in matches.previous_measurement_rows.items()}
    previous_names = [None] * len(circles)
    for index, old in matches.previous_name_rows.items():
        previous_names[index] = previous[old].marker
    names = _previous_names(circles, names, previous_names, centers, match_mm)
    _name_new_stickers(circles, names, auto, centers, used_names, warnings, match_mm=match_mm, warn_mm=warn_mm,
                       prefix=prefix)
    warnings += _fitted_twice(circles, centers, match_mm)
    for circle, name, old_name in zip(circles, names, previous_names):
        if old_name is not None and name != old_name:
            warnings.append(f"{circle.scan} {circle.source}: was {old_name}, now {name}")

    observations, by_name = _sticker_observation_list(circles, names, inherited, sigma_mm, warnings, apply_sigma)
    rows = _sticker_rows(circles, by_name, centers, auto, warnings, match_mm=match_mm)
    sigma_default = None if existing is None else existing.sigma_mm
    matched = set(matches.previous_measurement_rows.values())
    for index, observation in enumerate(previous):
        if index in matches.ambiguous_previous:
            warnings.append(f"{observation.scan} {observation.marker}: several observations give the same point; "
                            "the previous name and use decision were not carried over")
        elif index not in matched and _kept_unused(observation):
            warnings.append(f"{observation.scan} {observation.marker}: was not used ({observation.note}); no circle "
                            "gives the same point any more, so it is no longer set not used")
    by_circle = {o.circle_key: o for o in observations if o.circle_key is not None}
    names_kept = {old for new, old in matches.previous_name_rows.items() if names[new] == previous[old].marker}
    displaced = tuple(sorted({(row.scan, row.marker) for index, row in enumerate(previous) if index not in names_kept}))
    changed_slots = tuple(sorted({(old.scan, old.marker, by_circle[old.circle_key].marker)
                                 for old in previous if old.circle_key in by_circle
                                 and old.marker != by_circle[old.circle_key].marker
                                 and (old.scan, old.marker) in displaced}))
    return StickerMerge(MarkerSet(kept + observations, sigma_mm=sigma_default, retired_stickers=retired), rows, warnings, by_circle,
                        displaced_names=displaced, changed_slots=changed_slots, previous_observations=existing)


def _sticker_point(circle):
    radius = None if circle.diameter_mm is None or circle.merge_source is None else circle.diameter_mm / 2
    source = circle_key(circle.scan, circle.plane_id, circle.circle_index)
    return StickerPoint(circle.scan, circle.center, source, radius, circle.name if circle.merge_source else None)


def _name_new_stickers(circles, names, auto, centers, used_names, warnings, *, match_mm, warn_mm, prefix) -> None:
    """Name the circles still unnamed (in place): a hand-typed name of a circle of another scan
    within ``match_mm``, else a nearby circle's name, else a new name never written before; a
    new name with another scan's circle within ``warn_mm`` is warned about (once per pair)."""
    warned: set[frozenset[int]] = set()
    for index, circle in enumerate(circles):
        if names[index] is not None:
            continue
        distances = [
            (other_index, np.linalg.norm(centers[other_index] - centers[index]))
            for other_index, other in enumerate(circles) if other.scan != circle.scan
        ]
        near = [other_index for other_index, distance in distances if distance <= match_mm]
        named = sorted({names[other] for other in near if names[other] is not None and not auto[other]})
        if len(named) > 1:
            warnings.append(
                f"{circle.scan} {circle.source}: near {', '.join(named)}; named {named[0]}"
            )
        if named:
            names[index] = named[0]
            continue
        assigned = next((names[other] for other in near if names[other] is not None), None)
        if assigned is not None:
            names[index] = assigned
            continue
        number = 1
        while f"{prefix}{number:03d}" in used_names:
            number += 1
        name = f"{prefix}{number:03d}"
        names[index] = name
        used_names.add(name)
        maybe = [(other, distance) for other, distance in distances if match_mm < distance <= warn_mm]
        if maybe:
            other_index, distance = min(maybe, key=lambda candidate: candidate[1])
            pair = frozenset((index, other_index))
            if pair in warned:
                continue
            warned.add(pair)
            other = circles[other_index]
            warnings.append(
                f"{circle.scan} {circle.source} (new name {name}): "
                f"{other.scan} {other.source} is {distance:.1f} mm away; "
                "if it is the same sticker, give both the same name"
            )


def _fitted_twice(circles, centers, match_mm) -> list[str]:
    """Warnings for two circles of one scan at one place (one sticker fitted twice)."""
    warnings: list[str] = []
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            if circles[i].scan != circles[j].scan:
                continue
            separation = np.linalg.norm(centers[j] - centers[i])
            if separation <= match_mm:
                warnings.append(
                    f"{circles[i].scan}: {circles[i].source} and {circles[j].source} are "
                    f"{separation:.2f} mm apart (one sticker fitted twice? delete one)"
                )
    return warnings


def _sticker_observation_list(circles, names, inherited, sigma_mm, warnings, apply_sigma):
    """Write fresh fit values while keeping decisions about the same measurement."""
    observations = []
    by_name = {}
    for index, (circle, name) in enumerate(zip(circles, names)):
        by_name.setdefault(name, []).append(index)
        old = inherited.get(index)
        keep_excluded = old is not None and _kept_unused(old)
        saved_sigma = old.sigma_mm if old is not None and not apply_sigma else None
        if keep_excluded:
            warnings.append(f"{circle.scan} {circle.source} {name}: kept not used ({old.note})")
        observations.append(Observation(
            scan=circle.scan,
            marker=name,
            xyz=circle.center,
            use=not keep_excluded,
            sigma_mm=sigma_mm if saved_sigma is None else saved_sigma,
            note=_observation_note(old, circle, keep_excluded),
            source="" if old is None else old.source,
            kind=STICKER_CLASS,
            normal=circle.normal,
            offset_mm=circle.offset_mm,
            fit_sigma_mm=circle.fit_sigma_mm,
            face_xyz=circle.face_xyz,
            offset_n=circle.offset_n,
            offset_sigma_mm=circle.offset_sigma_mm,
            xyz_detect=circle.center_detect,
            plane_id=circle.plane_id,
            circle_index=circle.circle_index,
        ))
    return observations, by_name


def _observation_note(old, circle, keep_excluded):
    if old is None or not old.note or (not old.use and not keep_excluded):
        return circle.source
    if keep_excluded or not re.fullmatch(r".+/cir[0-9]+", old.note):
        return old.note
    return circle.source


def _sticker_rows(circles, by_name, centers, auto, warnings, *, match_mm) -> list[dict]:
    """One row per sticker name: its scans, the spread of its centres, whether it was named
    automatically; warns about a name used twice in a scan or centres far apart."""
    rows = []
    for name, indices in by_name.items():
        scan_counts = Counter(circles[index].scan for index in indices)
        repeated_scans = sorted(scan for scan, count in scan_counts.items() if count > 1)
        if repeated_scans:
            warnings.append(f"{name}: used more than once in {', '.join(repeated_scans)}")
        sticker_centers = centers[indices]
        spread = (float(np.max(np.linalg.norm(sticker_centers[:, None] - sticker_centers[None], axis=-1)))
                  if len(indices) > 1 else 0.0)
        if spread > match_mm:
            warnings.append(f"{name}: centers {spread:.2f} mm apart across scans (wrong name?)")
        rows.append(
            {"name": name, "scans": sorted(scan_counts), "spread_mm": spread, "auto": any(auto[i] for i in indices)}
        )
    rows.sort(key=lambda r: r["name"])
    return rows
