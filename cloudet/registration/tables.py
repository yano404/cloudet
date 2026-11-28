"""The Registration dock's tables as data (design notes, v2.3 A, B, E).

Read only, GUI-independent: from the adjustment in use (``transforms.json``'s document), the
markers, the photogrammetry points and their matches. One row per scan, per cone, per sticker
(its observations by scan, its photogrammetry point), and the photogrammetry points no sticker
was matched to; where each is in the common frame (for showing it in the 3D view); and the
leave-one-out judgements (``test`` of each observation, :class:`cloudet.registration.adjust.OutlierTest`
as saved).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "LEVEL_WORDS",
    "ConeRow",
    "ObsRow",
    "PhotoCell",
    "ScanRow",
    "StickerRow",
    "UnmatchedPoint",
    "cone_rows",
    "judgement",
    "marker_positions",
    "photo_positions",
    "scan_rows",
    "sticker_rows",
    "test_counts",
    "with_exact",
    "worst",
]

STICKER = "sticker"
LEVEL_WORDS = {"strong": "strongly suspect", "suspect": "suspect", "ok": "ok"}
_RANK = {"strong": 2, "suspect": 1, "ok": 0}


def judgement(test: dict | None) -> tuple[str, str, tuple]:
    """A saved test as (words, tooltip, sort key: most suspect first when sorted descending)."""
    if not test:
        return ("—", "Not tested: nothing else checks this observation.", (-1, 0.0))
    words = LEVEL_WORDS.get(test.get("level"), test.get("level", ""))
    how = ("Adjusted again without it, variance components estimated again (Check)" if test.get("exact") else
           "Left out with every weight kept (the update formula, at Adjust; Check adjusts again without each)")
    tip = (f"{how}: the others predict it with a gap of χ² = {test['chi2']:.1f} ({test['dof']} dof, "
           f"p = {test['p']:.2g}) against the predicted error. Suspect below p = 1 %, strongly below 0.1 %.")
    tag = "" if test.get("exact") else " (quick)"
    if test.get("stale"):
        tag = " (old)"
        now = test.get("now")
        tip = ("OLD: from a Check of an earlier adjustment, not the one in use (press Check again). " + tip
               + ("" if not now else f"\nThe adjustment in use, quick: {LEVEL_WORDS.get(now.get('level'), '')} "
                  f"(χ² = {now['chi2']:.1f}, p = {now['p']:.2g})."))
    return words + tag, tip, (_RANK.get(test.get("level"), 0), float(test["chi2"]))


def with_exact(doc: dict | None, loo: dict | None) -> dict | None:
    """``doc`` (transforms.json's) with the exact check's tests (:func:`cloudet.registration.run.leave_one_out`)
    in place of the update formula's, where it has them. A check of another adjustment (``loo["stale"]``,
    :func:`cloudet.registration.run.load_leave_one_out` with ``old``) gives its tests marked stale,
    with the adjustment's own quick test kept beside as ``now``."""
    if not doc or not loo:
        return doc
    stale = bool(loo.get("stale"))

    def pick(exact: dict | None, quick: dict | None) -> dict | None:
        if exact is None:
            return quick
        return {**exact, "stale": True, "now": quick} if stale else exact

    out = dict(doc)
    ph = doc.get("photogrammetry")
    if ph:
        exact = loo.get("photogrammetry", {})
        out["photogrammetry"] = {**ph, "points": [{**p, "test": pick(exact.get(p["name"]), p.get("test"))}
                                                  for p in ph.get("points", [])]}
    exact = loo.get("observations", {})
    out["observations"] = [{**o, "test": pick(exact.get(f"{o['scan']}/{o['marker']}"), o.get("test"))}
                           for o in doc.get("observations", [])]
    exact = loo.get("edges", {})
    out["edges"] = [{**e, "test": pick(exact.get(f"{e['source']}/{e['target']}"), e.get("test"))}
                    if e.get("used") else e for e in doc.get("edges", [])]
    return out


def worst(tests) -> dict | None:
    """The most suspect of some saved tests (None when none is tested)."""
    tests = [t for t in tests if t]
    return max(tests, key=lambda t: (_RANK.get(t.get("level"), 0), t["chi2"])) if tests else None


def test_counts(doc: dict | None) -> dict:
    """``{"photogrammetry"|"cones"|"stickers"|"edges": {"strong": n, "suspect": n, "tested": n}}``."""
    out = {k: {"strong": 0, "suspect": 0, "tested": 0} for k in ("photogrammetry", "cones", "stickers", "edges")}
    if not doc:
        return out
    for p in (doc.get("photogrammetry") or {}).get("points", []):
        _count(out["photogrammetry"], p.get("test"))
    for o in doc.get("observations", []):
        _count(out["stickers" if o.get("kind") == STICKER else "cones"], o.get("test"))
    for e in doc.get("edges", []):
        if e.get("used"):
            _count(out["edges"], e.get("test"))
    return out


def _count(c: dict, t: dict | None) -> None:
    if t:
        c["tested"] += 1
        if t.get("level") in ("strong", "suspect"):
            c[t["level"]] += 1


# ----------------------------------------------------------------------------- scans


@dataclass
class ScanRow:
    scan: str
    reference: bool = False
    status: str = ""  # "" (adjusted), "left out", "not adjusted"
    hops: int | None = None
    moved_mm: float | None = None
    position_um: float | None = None
    rotation_urad: float | None = None
    cones: int = 0
    stickers: int = 0
    edges: int = 0
    photogrammetry: int = 0


def scan_rows(doc: dict | None, scan_ids) -> list[ScanRow]:
    """One row per scan of the project: the adjustment's result and the observations tying it."""
    doc = doc or {}
    diag = doc.get("scans") or {}
    obs = doc.get("observations") or []
    photo_markers = {p["marker"] for p in (doc.get("photogrammetry") or {}).get("points", [])}
    rows = []
    for sid in scan_ids:
        r = ScanRow(sid)
        d = diag.get(sid)
        if d is None:
            r.status = ("left out" if sid in (doc.get("excluded_scans") or []) else "not adjusted" if doc else "")
        else:
            r.reference = bool(d.get("fixed"))
            r.hops = int(d.get("hops", 0))
            r.moved_mm = float(np.linalg.norm(d.get("displacement_mm") or [0, 0, 0]))
            r.position_um = float(d.get("translation_std_max_mm", 0.0)) * 1e3
            r.rotation_urad = float(d.get("rotation_std_max_urad", 0.0))
        mine = [o for o in obs if o["scan"] == sid]
        r.cones = sum(1 for o in mine if o.get("kind") != STICKER)
        r.stickers = sum(1 for o in mine if o.get("kind") == STICKER)
        r.photogrammetry = len({o["marker"] for o in mine if o.get("kind") == STICKER} & photo_markers)
        r.edges = sum(1 for e in doc.get("edges", []) if e.get("used") and sid in (e["source"], e["target"]))
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------- markers


@dataclass
class ObsRow:
    """One scan's observation of a marker (µm; normal / in-face parts for stickers)."""

    scan: str
    residual_um: float | None = None
    normal_um: float | None = None
    tangent_um: float | None = None
    normalized: float | None = None
    test: dict | None = None
    used: bool = True  # in the adjustment in use


@dataclass
class ConeRow:
    name: str
    obs: list[ObsRow] = field(default_factory=list)

    @property
    def test(self) -> dict | None:
        return worst(o.test for o in self.obs)


def _obs_rows(doc: dict, kind_is_sticker: bool) -> dict[str, list[ObsRow]]:
    out: dict[str, list[ObsRow]] = {}
    for o in (doc or {}).get("observations", []):
        if (o.get("kind") == STICKER) != kind_is_sticker:
            continue
        r = np.asarray(o.get("residual_mm") or [0, 0, 0], dtype=float)
        n, t = o.get("residual_normal_mm"), o.get("residual_tangent_mm")
        out.setdefault(o["marker"], []).append(ObsRow(
            o["scan"], float(np.linalg.norm(r)) * 1e3, None if n is None else n * 1e3,
            None if t is None else t * 1e3, o.get("normalized"), o.get("test")))
    return out


def cone_rows(doc: dict | None, markers=None) -> list[ConeRow]:
    """One row per cone (every marker that is not a sticker) of the adjustment in use; with
    ``markers`` (markers.json) also the cones it did not use (their observations marked unused)."""
    by = _obs_rows(doc or {}, False)
    if markers is not None:
        for o in markers.observations:
            if o.kind != STICKER and not any(r.scan == o.scan for r in by.get(o.marker, [])):
                by.setdefault(o.marker, []).append(ObsRow(o.scan, used=False))
    return [ConeRow(m, sorted(rows, key=lambda r: r.scan)) for m, rows in sorted(by.items())]


@dataclass
class PhotoCell:
    """The photogrammetry point matched to a sticker."""

    name: str
    state: str  # auto, by hand, excluded
    distance_um: float | None = None  # at the matching
    normal_um: float | None = None  # after the adjustment
    tangent_um: float | None = None
    test: dict | None = None


@dataclass
class StickerRow:
    name: str
    obs: list[ObsRow] = field(default_factory=list)
    photo: PhotoCell | None = None

    @property
    def obs_test(self) -> dict | None:
        return worst(o.test for o in self.obs)


@dataclass
class UnmatchedPoint:
    name: str
    nearest: str | None = None
    distance_mm: float | None = None


STATE_WORDS = {"auto": "auto", "fixed": "by hand", "excluded": "excluded"}


def sticker_rows(doc: dict | None, markers=None, points=None, matches=None,
                 positions: dict | None = None) -> tuple[list[StickerRow], list[UnmatchedPoint]]:
    """One row per sticker (markers.json's used stickers, and any the adjustment used) with its
    observations by scan and its photogrammetry point; and the used photogrammetry points matched
    to no sticker, with the nearest sticker (``positions``: :func:`marker_positions`)."""
    doc = doc or {}
    by = _obs_rows(doc, True)
    if markers is not None:
        for o in markers.used():
            if o.kind == STICKER and not any(r.scan == o.scan for r in by.get(o.marker, [])):
                by.setdefault(o.marker, []).append(ObsRow(o.scan, used=False))
    resid = {p["name"]: p for p in (doc.get("photogrammetry") or {}).get("points", [])}
    pairs = {} if matches is None else {p.marker: p for p in matches.pairs}
    rows = []
    for m in sorted(set(by) | set(pairs)):
        row = StickerRow(m, sorted(by.get(m, []), key=lambda r: r.scan))
        p = pairs.get(m)
        if p is not None:
            d = resid.get(p.photo) if not p.excluded else None
            n, t = (None, None) if d is None else (d.get("residual_normal_mm"), d.get("residual_tangent_mm"))
            row.photo = PhotoCell(p.photo, STATE_WORDS.get(p.state, p.state),
                                  None if p.distance_mm is None else p.distance_mm * 1e3,
                                  None if n is None else n * 1e3, None if t is None else t * 1e3,
                                  None if d is None else d.get("test"))
        rows.append(row)
    unmatched = []
    if points is not None:
        paired = {p.photo for p in pairs.values()}
        xyz = photo_positions(doc, points, matches)
        stick = {k: v for k, v in (positions or {}).items() if k in by}
        names = list(stick)
        P = np.array([stick[k] for k in names]) if names else np.zeros((0, 3))
        for pt in points.used():
            if pt.name in paired:
                continue
            u = UnmatchedPoint(pt.name)
            if pt.name in xyz and len(P):
                d = np.linalg.norm(P - xyz[pt.name], axis=1)
                k = int(np.argmin(d))
                u.nearest, u.distance_mm = names[k], float(d[k])
            unmatched.append(u)
    return rows, unmatched


# ----------------------------------------------------------------------------- where things are


def marker_positions(doc: dict | None, markers=None) -> dict[str, np.ndarray]:
    """Each marker's position in the common frame: the adjustment's estimate (saved since v2.3),
    else its used observations moved by their scans' transforms, averaged."""
    doc = doc or {}
    if doc.get("markers"):
        return {m: np.asarray(x, dtype=float) for m, x in doc["markers"].items()}
    T = {s: np.asarray(v, dtype=float) for s, v in (doc.get("transforms") or {}).items()}
    acc: dict[str, list] = {}
    for o in ([] if markers is None else markers.used()):
        if o.scan in T:
            acc.setdefault(o.marker, []).append(T[o.scan][:3, :3] @ np.asarray(o.xyz, float) + T[o.scan][:3, 3])
    return {m: np.mean(v, axis=0) for m, v in acc.items()}


def photo_positions(doc: dict | None, points, matches=None) -> dict[str, np.ndarray]:
    """The photogrammetry points moved into the common frame by the adjustment's similarity (the
    matching's when the adjustment has none)."""
    from cloudet.registration.photogrammetry import Similarity

    sim = ((doc or {}).get("photogrammetry") or {}).get("similarity")
    if sim:
        S = Similarity(np.asarray(sim["rotation"], float), np.asarray(sim["translation"], float), float(sim["scale"]))
    elif matches is not None:
        S = matches.similarity
    else:
        return {}
    return {p.name: S.apply(np.asarray(p.xyz, float)) for p in points.used()} if points is not None else {}
