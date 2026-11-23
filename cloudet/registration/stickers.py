"""Photogrammetry stickers fitted in Cloudet as marker observations.

Each scan has its own Cloudet project (one point cloud, ``groups/*.json``);
sticker circles are fitted there as circular features (plane group → u–v
map → Fit marker on a rim selection or from a click (rim fits), or Detect on face;
Φ = sticker diameter). A circle's name is the marker label: the same sticker
should get the same name in every scan.

:func:`sticker_observations` reads the circles of one project into plain
:class:`StickerCircle` records (no project paths);
:func:`merge_stickers` puts the records of several scans into a
:class:`MarkerSet` (class ``sticker``), naming unnamed circles by position.

A sticker's marker point is the **centre of its top (printed) surface**, the
point photogrammetry measures (:func:`marker_point`). A fitted circle lies on
the face the sticker is stuck on, so the point is the circle centre moved by
the measured sticker height along the circle's normal; a circle without a
measured height gives no marker point and is not exported.

Matching by position assumes the scans' exported frames already agree to a
few mm (true for clouds exported in the survey's world frame); circles of
different scans closer than ``match_mm`` are the same sticker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np

from cloudet.core.circle import on_face, sticker_height
from cloudet.project.schema import circle_from_json, circle_to_json
from cloudet.project.store import load_group_docs
from cloudet.registration.markers import MarkerSet, Observation

__all__ = [
    "MATCH_MM",
    "QUICK_FIT_WARNING",
    "StickerCircle",
    "StickerMerge",
    "circles_from_docs",
    "is_quick_fit",
    "centre_on_plane",
    "centre_to_face",
    "BAND_HEIGHT_WARNING",
    "height_from_band",
    "PLANE_CENTRE_WARNING",
    "RIM_FIT_REASONS",
    "marker_point",
    "NO_HEIGHT_WARNING",
    "merge_stickers",
    "select_features",
    "sticker_observations",
]

STICKER_CLASS = "sticker"
# Circles of different scans closer than this are one sticker (merge_stickers);
# within one scan, a rim fit this close replaces a quick fit (multiscan.sticker_table).
MATCH_MM = 3.0
QUICK_FIT_WARNING = "quick fit: refit with Fit marker on a rim selection (it then replaces this one)"


NO_HEIGHT_WARNING = "no sticker height measured: no surface centre, not exported"


def marker_point(c: dict) -> tuple[float, float, float] | None:
    """Centre of the sticker's top surface for a saved circle, or None without a height.

    The circle centre lies on the face the sticker sits on (Detect: the local
    datum; rim fits: ``center_on: face``; older rim fits: the group plane, see
    :func:`centre_on_plane`); ``normal_offset_mm`` is
    the sticker height along ``feature_normal`` (Detect / click) or the
    circle's own ``normal`` (rim fit), with either sign of the normal.
    """
    h = c.get("normal_offset_mm")
    if h is None:
        return None
    cir = circle_from_json(c)
    p = np.asarray(cir.center, dtype=np.float64) + float(h) * np.asarray(height_normal(c))
    return (float(p[0]), float(p[1]), float(p[2]))


def height_normal(c: dict) -> tuple[float, float, float]:
    """Unit normal that a saved circle's ``normal_offset_mm`` is measured along.

    ``feature_normal`` when present, else the saved ``normal`` as written
    (not :class:`Circle`'s re-oriented one).
    """
    n = np.asarray(c.get("feature_normal") or c["normal"], dtype=np.float64)
    n = n / np.linalg.norm(n)
    return (float(n[0]), float(n[1]), float(n[2]))


# Reasons of a rim fit (Fit marker on a selection, or from a click): precise.
RIM_FIT_REASONS = frozenset({"uv_selection", "rim_click"})


PLANE_CENTRE_WARNING = (
    "rim fit made before centres were put on the face: its surface centre may be off along the "
    "normal by the face's offset from the plane; refit it, or Move centres to face (open scan)"
)


BAND_HEIGHT_WARNING = (
    "height from the band just inside the rim (the print returned no points): less certain "
    "than a height from the inside (the band agrees with the inside to 0.03 mm for 90 % of "
    "the survey stickers, 0.17 mm at worst; only one sticker with a hole to check on)"
)


def height_from_band(c: Mapping) -> bool:
    """The sticker height was measured just inside the rim (core.circle.sticker_height)."""
    return c.get("height_from") == "rim_band"


def centre_on_plane(c: dict) -> bool:
    """A rim fit made before rim fits put their centre on the face around the sticker.

    Their marker point is off along the normal by the local face's offset
    from the plane. A rim fit made since always says where its centre is
    (``center_on``: ``face``, or ``plane`` when no face points were around
    it; it then has no height either and is not exported).
    """
    return bool(RIM_FIT_REASONS.intersection(c.get("reasons") or [])) and "center_on" not in c


def centre_to_face(c: Mapping, group_points: np.ndarray) -> dict | None:
    """Field changes that put an old rim fit's centre on the face.

    ``None`` when the face or the sticker cannot be measured from
    ``group_points`` (too few points around or inside it): the circle is
    left as it is, height included.

    For a circle :func:`centre_on_plane` is true for; ``group_points`` are the
    points of its group (what the rim fit measured the height on). The height
    and the face are measured as a rim fit does now
    (:func:`cloudet.core.circle.sticker_height` around the centre on the
    plane), and the centre moved onto the face, so the circle is what a refit
    on the same rim gives.
    """
    if not centre_on_plane(dict(c)):
        raise ValueError(f"circle {c.get('name')!r} is not a rim fit with its centre on the plane")
    circle = circle_from_json(dict(c))
    height = sticker_height(group_points, circle)
    if height["face_offset_mm"] is None or height["normal_offset_mm"] is None:
        return None
    h = height["normal_offset_mm"]
    quality = dict(c.get("feature_quality") or {})
    quality["feature_height_mm"] = h
    return {
        **circle_to_json(on_face(circle, height["face_offset_mm"])),
        "center_on": "face",
        "normal_offset_mm": h,
        "height_from": height["height_from"],
        "feature_quality": quality,
    }


def is_quick_fit(c: dict) -> bool:
    """A circular feature from the whole-face search (Detect on face, or the
    removed Click to fit and click detection), not from a rim fit (Fit marker
    on a selection or from a click: :data:`RIM_FIT_REASONS`).

    Such centres are a few times less precise; they are still exported, and
    the Markers table asks for a refit.
    """
    reasons = c.get("reasons") or []
    return "circular_feature" in reasons and not RIM_FIT_REASONS.intersection(reasons)


@dataclass(frozen=True)
class StickerCircle:
    """One fitted marker circle of one scan; ``name`` is ``None`` when unnamed."""

    scan: str
    name: str | None
    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    offset_mm: float | None
    fit_sigma_mm: float | None
    source: str  # "<group name>/cir<index>"


@dataclass
class StickerMerge:
    markers: MarkerSet
    rows: list[dict] = field(default_factory=list)  # one per sticker: name, scans, spread_mm, auto
    warnings: list[str] = field(default_factory=list)


def sticker_observations(
    cloudet_project: str | Path,
    scan: str,
    *,
    select: Callable[[dict], bool] | None = None,
) -> list[StickerCircle]:
    """Circles saved in a Cloudet project, as sticker circles of ``scan``.

    ``select(circle_json)`` keeps only the circles used for registration
    (default: all); see :func:`select_features`. Names given automatically in
    Cloudet (``name_auto``, e.g. S001 from feature detection) are per project,
    so they are dropped here and matched by position instead.
    """
    return circles_from_docs(load_group_docs(cloudet_project), scan, select=select)


def circles_from_docs(
    docs: list[dict],
    scan: str,
    *,
    select: Callable[[dict], bool] | None = None,
) -> list[StickerCircle]:
    """:func:`sticker_observations` on group documents already in memory.

    ``docs`` need ``name`` (or ``group_id``) and ``fit.circles`` as saved in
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
            out.append(
                StickerCircle(
                    scan=scan,
                    name=name,
                    center=top,
                    normal=height_normal(c),
                    offset_mm=_opt_float(c.get("normal_offset_mm")),
                    fit_sigma_mm=_opt_float(c.get("center_sigma_mm")),
                    source=label,
                )
            )
    return out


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
        if "circular_feature" not in (c.get("reasons") or []):
            return False
        if not include_warned and c.get("status") not in (None, "ok"):
            return False
        if diameter_mm is not None and abs(float(c.get("diameter_mm", 0.0)) - diameter_mm) > tol_mm:
            return False
        return True

    return keep


def _opt_float(v) -> float | None:
    return None if v is None else float(v)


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
    circles get the name of a circle of another scan within ``match_mm``
    (a named one if there is one), else a new ``<prefix>NNN``. ``sigma_mm``
    is the a-priori noise per coordinate; the adjustment re-estimates it
    for the class (variance components).

    Names always win over positions: circles with the same name are one
    sticker however far apart (with a warning beyond ``match_mm``), and
    position matching only names circles that have no name. Frames of scans
    far apart in the survey chain can disagree by more than ``match_mm``, so
    an unnamed circle that gets a new name although another scan has a
    circle within ``warn_mm`` is reported: name both to match them.

    ``rows`` lists every sticker (scans that see it, largest distance
    between its centers); ``warnings`` flags a name used twice in one scan,
    two circles of one scan within ``match_mm`` (one sticker fitted twice),
    a name whose centers are more than ``match_mm`` apart, an unnamed circle
    near two different names, and the ``warn_mm`` case above.
    """
    replaced = {c.scan for c in circles} | set(scans or ())
    kept = [] if existing is None else [
        o for o in existing.observations if not (o.kind == STICKER_CLASS and o.scan in replaced)
    ]
    used_names = {o.marker for o in kept} | {c.name for c in circles if c.name}
    warnings: list[str] = []

    names: list[str | None] = [c.name for c in circles]
    auto = [n is None for n in names]
    warned: set[frozenset[int]] = set()
    P = np.array([c.center for c in circles], dtype=np.float64).reshape(-1, 3)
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

    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            if circles[i].scan == circles[j].scan and np.linalg.norm(P[j] - P[i]) <= match_mm:
                warnings.append(
                    f"{circles[i].scan}: {circles[i].source} and {circles[j].source} are "
                    f"{np.linalg.norm(P[j] - P[i]):.2f} mm apart (one sticker fitted twice? delete one)"
                )

    new = []
    by_name: dict[str, list[int]] = {}
    for i, c in enumerate(circles):
        by_name.setdefault(names[i], []).append(i)
        new.append(
            Observation(
                scan=c.scan,
                marker=names[i],
                xyz=c.center,
                sigma_mm=sigma_mm,
                note=c.source,
                kind=STICKER_CLASS,
                normal=c.normal,
                offset_mm=c.offset_mm,
                fit_sigma_mm=c.fit_sigma_mm,
            )
        )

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
    sigma_default = None if existing is None else existing.sigma_mm
    return StickerMerge(MarkerSet(kept + new, sigma_mm=sigma_default), rows, warnings)
