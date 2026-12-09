"""Photogrammetry stickers fitted in Cloudet as marker observations.

Each scan has its own Cloudet project (one point cloud, ``groups/*.json``);
sticker circles are fitted there as circular features (plane group → u–v
map → Fit marker on a rim selection or from a click (rim fits), or Detect on face;
Φ = sticker diameter). A circle's name is the marker label: the same sticker
should get the same name in every scan.

:func:`circles_from_docs` reads the circles of one scan's group documents into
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

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from cloudet.mark.constants import FEW_DOT_POINTS, MATCH_MM, RIM_MAX_MOVE_MM, SAME_POINT_MM
from cloudet.data.constants import STICKER_CENTRE_WARNING_MM as DETECT_DISAGREE_MM
from cloudet.core.circle import rim_fit_finish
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
    "marker_point",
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
    marker_point,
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
    source: str  # "<group name>/cir<index>"
    face_xyz: tuple[float, float, float] | None = None
    offset_n: int | None = None
    offset_sigma_mm: float | None = None
    center_detect: tuple[float, float, float] | None = None  # the marker point with Detect's centre


@dataclass
class StickerMerge:
    markers: MarkerSet
    rows: list[dict] = field(default_factory=list)  # one per sticker: name, scans, spread_mm, auto
    # what changes the export or can break the adjustment (asked before export)
    warnings: list[str] = field(default_factory=list)
    names: dict[tuple[str, str], str] = field(default_factory=dict)  # (scan, source) -> sticker name
    # what each row's Status says too (quality warnings): counted, not asked about
    notes: list[str] = field(default_factory=list)
    replaced_scans: frozenset[str] = frozenset()  # scans whose stickers this export replaces


def _kept_unused(o: Observation) -> bool:
    """Set not used by a decision about this measurement, not because its file
    is older or its fields disagree (those are replaced by the export)."""
    return o.kind == STICKER_CLASS and not o.use and o.has_dot_point() and o.dot_point_error() is None


def circles_from_docs(
    docs: list[dict],
    scan: str,
    *,
    select: Callable[[dict], bool] | None = None,
) -> list[StickerCircle]:
    """The circles of a scan's group documents, as sticker circles of ``scan``.

    ``select(circle_json)`` keeps only the circles used for registration
    (default: all); see :func:`select_features`. Names given automatically in
    Cloudet (``name_auto``, e.g. S001 from feature detection) are per project,
    so they are dropped here and matched by position instead. ``docs`` need ``name`` (or ``group_id``) and ``fit.circles`` as saved in
    ``groups/group_*.json``. ``center`` is the :func:`marker_point`; circles
    without one are left out.
    """
    out = []
    for doc in docs:
        gname = str(doc.get("name", f"G{doc['group_id']}"))
        for c in (doc.get("fit") or {}).get("circles") or []:
            if select is not None and not select(c):
                continue
            top = marker_point(c)
            if top is None:
                continue
            name = c.get("name")
            name = name.strip() if isinstance(name, str) and name.strip() else None
            ci = int(c.get("circle_index", 0))
            label = f"{gname}/cir{ci}"
            if c.get("name_auto"):
                name = None
            dot = c["dot"]
            out.append(
                StickerCircle(
                    scan=scan,
                    name=name,
                    center=top,
                    normal=tuple(float(x) for x in dot["normal"]),
                    offset_mm=float(dot["height_mm"]),
                    fit_sigma_mm=_opt_float(c.get("center_sigma_mm")),
                    source=label,
                    face_xyz=tuple(float(x) for x in dot["face_xyz"]),
                    offset_n=int(dot["n_dot"]),
                    offset_sigma_mm=_opt_float(dot.get("height_sigma_mm")),
                    center_detect=detect_marker_point(c),
                )
            )
    return out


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
    previous: list[Observation],
    P: np.ndarray,
    match_mm: float,
) -> tuple[list[str | None], list[str | None]]:
    """``(names, was)``: ``was`` is each circle's name in the previous export
    (its scan's sticker at the same point, within ``match_mm``), and unnamed
    circles keep it, so names stay stable from one export to the next. A
    name given by hand that is a previous name means that sticker (names win
    over positions): the previous owner keeps it too. Circles of different
    scans at one point (within ``match_mm``) are one sticker: when they kept
    different names, the one given by hand near them, else the smallest, is
    used. Every change from ``was`` is warned by :func:`merge_stickers`."""
    out, was = list(names), []
    for i, c in enumerate(circles):
        cand = [(float(np.linalg.norm(np.asarray(o.xyz) - P[i])), o.marker) for o in previous if o.scan == c.scan]
        cand = [x for x in cand if x[0] <= match_mm]
        was.append(min(cand)[1] if cand else None)
        if out[i] is None:
            out[i] = was[i]
    for i in [i for i in range(len(circles)) if names[i] is None and out[i] is not None]:
        near = [j for j in range(len(circles)) if circles[j].scan != circles[i].scan
                and out[j] is not None and np.linalg.norm(P[j] - P[i]) <= match_mm]
        by_hand = sorted({names[j] for j in near if names[j] is not None})
        others = by_hand or sorted({out[j] for j in near} | {out[i]})
        if others and others[0] != out[i]:
            out[i] = others[0]
    return out, was


def merge_stickers(
    circles: list[StickerCircle],
    existing: MarkerSet | None = None,
    *,
    sigma_mm: float = 0.05,
    match_mm: float = MATCH_MM,
    warn_mm: float = 15.0,
    prefix: str = "S",
    scans: Iterable[str] | None = None,
) -> StickerMerge:
    """Sticker observations of ``circles`` added to ``existing``.

    Sticker observations already in ``existing`` for the scans in ``circles``
    (and for ``scans``, so a scan whose circles were all removed loses its
    old stickers too) are replaced; everything else (cones, other scans) is
    kept. Unnamed
    circles keep the name of ``existing``'s sticker of their scan at the same
    point (:func:`_previous_names`), else get the name of a circle of another
    scan within ``match_mm`` (a named one if there is one), else a new
    ``<prefix>NNN`` that no sticker of ``existing`` had. ``sigma_mm``
    is the a-priori noise per coordinate; the adjustment re-estimates it
    for the class (variance components). The noise along the sticker's
    normal and in its face is a setting of the adjustment
    (``RegistrationParams.sticker_sigma_*``), not written here.

    Names always win over positions: circles with the same name are one
    sticker however far apart (with a warning beyond ``match_mm``), and
    position matching only names circles that have no name. Frames of scans
    far apart in the survey chain can disagree by more than ``match_mm``, so
    an unnamed circle that gets a new name although another scan has a
    circle within ``warn_mm`` is reported: name both to match them.

    A sticker observation of ``existing`` set not used (``use: false``,
    why in its note) stays so, with its note, while a circle of the same scan
    gives the same point; otherwise that decision is dropped, with a warning.
    Stickers read as not used only because they are older are replaced.

    ``rows`` lists every sticker (scans that see it, largest distance
    between its centers); ``names`` gives each circle's sticker name by
    ``(scan, source)``; ``warnings`` flags a name used twice in one scan,
    two circles of one scan within ``match_mm`` (one sticker fitted twice),
    a name whose centers are more than ``match_mm`` apart, an unnamed circle
    near two different names, and the ``warn_mm`` case above.
    """
    replaced = {c.scan for c in circles} | set(scans or ())
    kept = [] if existing is None else [
        o for o in existing.observations if not (o.kind == STICKER_CLASS and o.scan in replaced)
    ]
    unused = [] if existing is None else [
        o for o in existing.observations if o.scan in replaced and _kept_unused(o)
    ]
    explicit = {c.name for c in circles if c.name}
    previous = [] if existing is None else [
        o for o in existing.observations if o.kind == STICKER_CLASS and o.scan in replaced
    ]
    # A name once written is not given to another sticker (photogrammetry
    # pairs and decisions refer to it), even when its circles are gone.
    used_names = {o.marker for o in kept} | explicit | {o.marker for o in previous}
    warnings: list[str] = []

    names: list[str | None] = [c.name for c in circles]
    auto = [n is None for n in names]
    P = np.array([c.center for c in circles], dtype=np.float64).reshape(-1, 3)
    names, was = _previous_names(circles, names, previous, P, match_mm)
    _name_new_stickers(circles, names, auto, P, used_names, warnings, match_mm=match_mm, warn_mm=warn_mm,
                       prefix=prefix)
    warnings += _fitted_twice(circles, P, match_mm)
    # one place says every name that changed since the previous export, however it changed
    for i, c in enumerate(circles):
        if was[i] is not None and names[i] != was[i]:
            warnings.append(f"{c.scan} {c.source}: was {was[i]}, now {names[i]}")

    new, by_name, still_unused = _sticker_observation_list(circles, names, unused, sigma_mm, warnings)
    rows = _sticker_rows(circles, by_name, P, auto, warnings, match_mm=match_mm)
    sigma_default = None if existing is None else existing.sigma_mm
    for k, o in enumerate(unused):
        if k not in still_unused:
            warnings.append(
                f"{o.scan} {o.marker}: was not used ({o.note}); no circle of this export gives the "
                "same point any more (measured again or removed), so it is no longer set not used"
            )
    return StickerMerge(MarkerSet(kept + new, sigma_mm=sigma_default), rows, warnings,
                        {(c.scan, c.source): names[i] for i, c in enumerate(circles)})


def _name_new_stickers(circles, names, auto, P, used_names, warnings, *, match_mm, warn_mm, prefix) -> None:
    """Name the circles still unnamed (in place): a hand-typed name of a circle of another scan
    within ``match_mm``, else a nearby circle's name, else a new name never written before; a
    new name with another scan's circle within ``warn_mm`` is warned about (once per pair)."""
    warned: set[frozenset[int]] = set()
    for i in range(len(circles)):
        if names[i] is not None:
            continue
        near = [
            j for j in range(len(circles))
            if j != i and circles[j].scan != circles[i].scan
            and np.linalg.norm(P[j] - P[i]) <= match_mm
        ]
        named = sorted({names[j] for j in near if names[j] is not None and not auto[j]})
        if len(named) > 1:
            warnings.append(
                f"{circles[i].scan} {circles[i].source}: near {', '.join(named)}; named {named[0]}"
            )
        if named:
            names[i] = named[0]
            continue
        group = [j for j in near if names[j] is not None]
        if group:
            names[i] = names[group[0]]
            continue
        k = 1
        while f"{prefix}{k:03d}" in used_names:
            k += 1
        names[i] = f"{prefix}{k:03d}"
        used_names.add(names[i])
        maybe = [
            j for j in range(len(circles))
            if circles[j].scan != circles[i].scan
            and match_mm < np.linalg.norm(P[j] - P[i]) <= warn_mm
        ]
        if maybe:
            j = min(maybe, key=lambda j: np.linalg.norm(P[j] - P[i]))
            if frozenset((i, j)) in warned:
                continue
            warned.add(frozenset((i, j)))
            warnings.append(
                f"{circles[i].scan} {circles[i].source} (new name {names[i]}): "
                f"{circles[j].scan} {circles[j].source} is {np.linalg.norm(P[j] - P[i]):.1f} mm away; "
                "if it is the same sticker, give both the same name"
            )


def _fitted_twice(circles, P, match_mm) -> list[str]:
    """Warnings for two circles of one scan at one place (one sticker fitted twice)."""
    warnings: list[str] = []
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            if circles[i].scan == circles[j].scan and np.linalg.norm(P[j] - P[i]) <= match_mm:
                warnings.append(
                    f"{circles[i].scan}: {circles[i].source} and {circles[j].source} are "
                    f"{np.linalg.norm(P[j] - P[i]):.2f} mm apart (one sticker fitted twice? delete one)"
                )
    return warnings


def _sticker_observation_list(circles, names, unused, sigma_mm, warnings):
    """One observation per circle (kept not used when a not-used sticker of the earlier file gives
    the same point); returns (observations, circle indices by name, the not-used kept)."""
    new = []
    by_name: dict[str, list[int]] = {}
    still_unused: set[int] = set()
    for i, c in enumerate(circles):
        by_name.setdefault(names[i], []).append(i)
        was = next((k for k, o in enumerate(unused) if o.scan == c.scan
                    and max(abs(a - b) for a, b in zip(o.xyz, c.center)) <= SAME_POINT_MM), None)
        if was is not None:
            still_unused.add(was)
            warnings.append(f"{c.scan} {c.source} {names[i]}: kept not used ({unused[was].note})")
        new.append(
            Observation(
                scan=c.scan,
                marker=names[i],
                xyz=c.center,
                use=was is None,
                sigma_mm=sigma_mm,
                note=c.source if was is None else unused[was].note,
                kind=STICKER_CLASS,
                normal=c.normal,
                offset_mm=c.offset_mm,
                fit_sigma_mm=c.fit_sigma_mm,
                face_xyz=c.face_xyz,
                offset_n=c.offset_n,
                offset_sigma_mm=c.offset_sigma_mm,
                xyz_detect=c.center_detect,
            )
        )
    return new, by_name, still_unused


def _sticker_rows(circles, by_name, P, auto, warnings, *, match_mm) -> list[dict]:
    """One row per sticker name: its scans, the spread of its centres, whether it was named
    automatically; warns about a name used twice in a scan or centres far apart."""
    rows = []
    for name, idx in by_name.items():
        seen = [circles[i].scan for i in idx]
        dup = sorted({s for s in seen if seen.count(s) > 1})
        if dup:
            warnings.append(f"{name}: used more than once in {', '.join(dup)}")
        Q = P[idx]
        spread = float(np.max(np.linalg.norm(Q[:, None] - Q[None], axis=-1))) if len(idx) > 1 else 0.0
        if spread > match_mm:
            warnings.append(f"{name}: centers {spread:.2f} mm apart across scans (wrong name?)")
        rows.append(
            {"name": name, "scans": sorted(set(seen)), "spread_mm": spread, "auto": any(auto[i] for i in idx)}
        )
    rows.sort(key=lambda r: r["name"])
    return rows
