"""Photogrammetry stickers fitted in Cloudet as marker observations.

Each scan has its own Cloudet project (one point cloud, ``groups/*.json``);
marker circles are fitted there (plane group → u–v map → rim selection →
Fit circle, Φ fixed). A circle's name is the marker label: the same sticker
should get the same name in every scan.

:func:`sticker_observations` reads the circles of one project;
:func:`merge_stickers` puts the circles of several scans into a
:class:`MarkerSet` (class ``sticker``), naming unnamed circles by position.

Matching by position assumes the scans' exported frames already agree to a
few mm (true for clouds exported in the survey's world frame); circles of
different scans closer than ``match_mm`` are the same sticker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import numpy as np

from cloudet.project.schema import circle_from_json
from cloudet.project.store import load_group_docs
from cloudet.registration.markers import MarkerSet, Observation

__all__ = ["StickerCircle", "StickerMerge", "merge_stickers", "sticker_observations"]

STICKER_CLASS = "sticker"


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


def sticker_observations(cloudet_project: str | Path, scan: str) -> list[StickerCircle]:
    """Marker circles saved in a Cloudet project, as circles of ``scan``."""
    out = []
    for doc in load_group_docs(cloudet_project):
        gname = str(doc.get("name", f"G{doc['group_id']}"))
        for c in (doc.get("fit") or {}).get("circles") or []:
            cir = circle_from_json(c)
            name = c.get("name")
            name = name.strip() if isinstance(name, str) and name.strip() else None
            ci = int(c.get("circle_index", 0))
            out.append(
                StickerCircle(
                    scan=scan,
                    name=name,
                    center=tuple(float(v) for v in cir.center),
                    normal=tuple(float(v) for v in cir.normal),
                    offset_mm=_opt_float(c.get("normal_offset_mm")),
                    fit_sigma_mm=_opt_float(c.get("center_sigma_mm")),
                    source=f"{gname}/cir{ci}",
                )
            )
    return out


def _opt_float(v) -> float | None:
    return None if v is None else float(v)


def merge_stickers(
    circles: list[StickerCircle],
    existing: MarkerSet | None = None,
    *,
    sigma_mm: float = 0.05,
    match_mm: float = 3.0,
    warn_mm: float = 15.0,
    prefix: str = "S",
) -> StickerMerge:
    """Sticker observations of ``circles`` added to ``existing``.

    Sticker observations already in ``existing`` for the scans in ``circles``
    are replaced; everything else (cones, other scans) is kept. Unnamed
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
    a name whose centers are more than ``match_mm`` apart, an unnamed circle
    near two different names, and the ``warn_mm`` case above.
    """
    scans = {c.scan for c in circles}
    kept = [] if existing is None else [
        o for o in existing.observations if not (o.kind == STICKER_CLASS and o.scan in scans)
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
