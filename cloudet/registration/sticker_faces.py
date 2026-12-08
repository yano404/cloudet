"""Faces from the photogrammetry's stickers (Measure stage 2, §1).

The stickers of one face share a name's head and its face letter (ZBOXU11, ZBOXU12, … → group ``ZBOXU``,
face ``BOX_U``). A group's points (moved into the registered frame by the registration's similarity) give
the face's plane; each scan is read in a slab about it and picked from seeds on the ring around each sticker
(12–40 mm from its centre: off the sticker and its black rim), so a face cut in two by a blind spot (BOX U's
left and right parts) is one face when its stickers are on both parts. A group whose stickers lie on parallel
planes at different heights (a stepped face) is not merged: its parts are separate faces, each with its own
stickers (:func:`split_by_height`). Each scan's pick becomes, as Measure's P does, the source-cloud vertex
numbers and a plane fitted in the scan's own frame (:class:`~cloudet.registration.measure_pick.PickMember`).
GUI-independent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cloudet.registration.se3 import rotate_vector
from cloudet.project.rules import STEP_GAP_MM as SPLIT_GAP_MM

__all__ = ["GroupResult", "StickerPart", "extract_group", "face_name", "outward_normal", "photo_points",
           "shape_outward", "split_by_height", "sticker_groups"]

STICKER_RE = re.compile(r"^(?P<head>[A-Za-z]+\d*[A-Za-z]+?)(?P<num>\d+)$")
RING_MM = (12.0, 40.0)  # the seeds' ring about a sticker's centre (off the sticker and its rim)
SEED_BAND_MM = 3.0  # a seed lies this close to the stickers' plane

SLAB_MM = 10.0  # each scan is read within this of the stickers' plane …
MARGIN_MM = 300.0  # … over the stickers' extent widened by this
SAME_FACE_DEG = 10.0
MIN_RING_POINTS = 20
SCREEN_MIN = 20


def sticker_groups(names) -> dict[str, list[str]]:
    """Group the photogrammetry points' names by their head (the name less its trailing number)."""
    out: dict[str, list[str]] = {}
    for n in names:
        m = STICKER_RE.match(str(n))
        if m:
            out.setdefault(m.group("head"), []).append(str(n))
    return {k: sorted(v, key=lambda s: (len(s), s)) for k, v in sorted(out.items())}


def face_name(head: str) -> str:
    """ZBOXU → BOX_U, ZBL1D → B1_D: the head less a leading Z, its last letter the face."""
    h = head[1:] if head.upper().startswith("Z") and len(head) > 2 else head
    return f"{h[:-1]}_{h[-1]}"


def photo_points(root: str | Path, reg: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every photogrammetry point in the registered frame (the registration's similarity) with its given
    covariance turned likewise: name → (xyz, 3 × 3)."""
    from cloudet.registration.photogrammetry import load_photogrammetry

    pts = load_photogrammetry(root)
    if pts is None:
        return {}
    sim = (reg.get("photogrammetry") or {}).get("similarity")
    if sim is None:
        raise ValueError("the registration does not relate the photogrammetry to the scans (adjust with it)")
    M = float(sim.get("scale", 1.0)) * np.asarray(sim["rotation"], dtype=np.float64)
    t = np.asarray(sim["translation"], dtype=np.float64)
    return {p.name: (M @ np.asarray(p.xyz, dtype=np.float64) + t, M @ pts.covariance_of(p, 0.1) @ M.T)
            for p in pts.points}


def outward_normal(root: str | Path, names, transforms: dict) -> np.ndarray | None:
    """The side the stickers ``names`` stand out to (registered frame): from the registration's sticker
    observations of the stickers they are matched to (each dot top is its face point plus its offset along
    the normal: xyz − face_xyz, else the observation's normal), turned by their scans' transforms. None when
    none of them is matched or observed with a normal (the side is then unknown)."""
    from cloudet.registration.markers import load_markers
    from cloudet.registration.photogrammetry import load_matches

    matches, markers = load_matches(root), load_markers(root)
    if matches is None or markers is None:
        return None
    marker_of = {p.photo: p.marker for p in matches.used_pairs()}
    want = {marker_of[n] for n in names if n in marker_of}
    acc = np.zeros(3)
    for o in markers.observations:
        if o.marker not in want or o.scan not in transforms or not o.use:
            continue
        if o.face_xyz is not None and o.offset_mm:
            v = np.asarray(o.xyz, dtype=np.float64) - np.asarray(o.face_xyz, dtype=np.float64)
        elif o.normal is not None:
            v = np.asarray(o.normal, dtype=np.float64)
        else:
            continue
        if np.linalg.norm(v) == 0:
            continue
        acc += rotate_vector(transforms[o.scan], v / np.linalg.norm(v))
    k = float(np.linalg.norm(acc))
    return None if k == 0 else acc / k


def shape_outward(names, points: dict) -> np.ndarray | None:
    """The side the stickers ``names`` stand out to, from the detector's shape: away from the centroid of all
    the photogrammetry points of the same detector (the name's head less its face letter: ZBOXU11 → ZBOX),
    along the stickers' plane normal. ``points``: name → xyz (one frame). None when the detector has no other
    face's stickers, or its centroid lies (within 5 mm) on the stickers' plane (D86)."""
    def detector(n):
        m = STICKER_RE.match(str(n))
        return None if m is None else m.group("head")[:-1]

    names = [n for n in names if n in points]
    if len(names) < 3:
        return None
    dets = {detector(n) for n in names}
    if len(dets) != 1 or None in dets:
        return None
    d = dets.pop()
    others = [np.asarray(points[n], dtype=np.float64) for n in points if detector(n) == d and n not in set(names)]
    if not others:
        return None
    P = np.array([np.asarray(points[n], dtype=np.float64) for n in names])
    n, c = _plane(P)
    off = float((c - np.mean(others + list(P), axis=0)) @ n)
    if abs(off) < 5.0:
        return None
    return n if off > 0 else -n


def _plane(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = P.mean(axis=0)
    n = np.linalg.eigh((P - c).T @ (P - c))[1][:, 0]
    return n, c


def _levels(h: np.ndarray, gap_mm: float) -> list[np.ndarray]:
    order = np.argsort(h)
    return np.split(order, np.flatnonzero(np.diff(h[order]) > gap_mm) + 1)


def split_by_height(P: np.ndarray, gap_mm: float = SPLIT_GAP_MM, level_mm: float = 1.0) -> list[np.ndarray]:
    """The stickers (points P) as faces: one when they lie within ``gap_mm`` / 2 of their plane; otherwise
    the normal (of their plane or of a plane through three of them) along which their heights fall into the
    fewest levels — neighbours more than ``gap_mm`` apart, each level within ``level_mm`` — and the levels.
    (Their own plane alone is tilted by a step whose levels sit on different sides.) Returns index arrays."""
    from itertools import combinations

    idx = np.arange(len(P))
    if len(P) < 4:
        return [idx]
    n, c = _plane(P)
    r = (P - c) @ n
    if np.abs(r).max() <= gap_mm / 2:
        return [idx]
    best = None
    for tri in [None, *combinations(range(len(P)), 3)]:
        if tri is None:
            m = n
        else:
            m = np.cross(P[tri[1]] - P[tri[0]], P[tri[2]] - P[tri[0]])
            if np.linalg.norm(m) < 1e-9:
                continue
            m = m / np.linalg.norm(m)
        h = P @ m
        levels = _levels(h, gap_mm)
        if any(np.ptp(h[lv]) > level_mm for lv in levels) or len(levels) < 1:
            continue
        spread = float(sum(np.var(h[lv]) * len(lv) for lv in levels))
        key = (len(levels), spread)
        if best is None or key < best[0]:
            best = (key, levels)
    if best is None:  # no normal gives tidy levels: one face (its fit says how far the stickers scatter)
        return [idx]
    return sorted((np.sort(lv) for lv in best[1]), key=lambda lv: int(lv[0]))  # in the stickers' order


@dataclass
class StickerPart:
    name: str
    stickers: list  # the photogrammetry points' names
    points: np.ndarray  # their registered positions
    normal: np.ndarray  # the stickers' plane's normal, towards the scans that see it
    members: dict = field(default_factory=dict)  # scan → PickMember
    seeds: dict = field(default_factory=dict)  # scan → the stickers it was seeded at
    refused: dict = field(default_factory=dict)  # scan → why its pick was not taken
    heights_mm: list = field(default_factory=list)  # the stickers off their plane (mm)


@dataclass
class GroupResult:
    head: str
    parts: list
    note: str = ""

    @property
    def split(self) -> bool:
        return len(self.parts) > 1


def _axes(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def extract_group(root: str | Path, head: str, names: list[str], *, transforms: dict, points: dict, detection,
                  scans=None, display=None, name: str | None = None, read=None, progress=None) -> GroupResult:
    """The faces of one sticker group: split by height, then each part picked on every scan that sees it
    (``display``: scan → its display points, registered, to screen scans before reading; ``read(scan, origin,
    n, u, v, us, vs, band)``: a Crop of the scan (default: :func:`face_gap.read_slab` through its block
    cache)). ``points``: :func:`photo_points`. ``transforms``: scan → 4×4 (exported → registered)."""
    from cloudet.fit.picking import pick_plane_region

    say = progress or (lambda _t: None)
    names = [n for n in names if n in points]
    if len(names) < 3:
        return GroupResult(head, [], f"{head}: {len(names)} sticker(s) with photogrammetry (3 are needed)")
    P = np.array([points[n][0] for n in names])
    base = name or face_name(head)
    split = split_by_height(P)
    scans = list(transforms) if scans is None else [s for s in scans if s in transforms]
    read = read or _reader(root, transforms)
    parts = []
    for k, ix in enumerate(split):
        part_names = [names[i] for i in ix]
        Q = P[ix]
        pname = base if len(split) == 1 else f"{base}_{k + 1}"
        if len(Q) >= 3:
            n, c = _plane(Q)
        else:  # fewer than 3 stickers on this level: the group's normal through them
            n, c = _plane(P)[0], Q.mean(axis=0)
        u, v = _axes(n)
        r_h = ((Q - c) @ n).tolist()
        part = StickerPart(pname, part_names, Q, n, heights_mm=r_h)
        qu, qv = (Q - c) @ u, (Q - c) @ v
        us = (float(qu.min()) - MARGIN_MM, float(qu.max()) + MARGIN_MM)
        vs = (float(qv.min()) - MARGIN_MM, float(qv.max()) + MARGIN_MM)
        side = []
        for s in scans:
            if display is not None and s in display:
                d = np.asarray(display[s], dtype=np.float64) - c
                m = (np.abs(d @ n) <= SLAB_MM) & (d @ u >= us[0]) & (d @ u <= us[1]) & (d @ v >= vs[0]) & (d @ v <= vs[1])
                if int(np.count_nonzero(m)) < SCREEN_MIN:
                    continue
            say(f"{pname}: reading {s} ...")
            crop = read(s, c, n, u, v, us, vs, SLAB_MM)
            X = crop.registered(transforms[s])
            if not len(X):
                continue
            rel = X - c
            h = rel @ n
            pu, pv = rel @ u, rel @ v
            taken = np.zeros(len(X), dtype=bool)
            seeded = []
            for j, sn in enumerate(part_names):
                du, dv = pu - qu[j], pv - qv[j]
                rad = np.hypot(du, dv)
                ring = np.flatnonzero((rad >= RING_MM[0]) & (rad <= RING_MM[1]) & (np.abs(h - r_h[j]) <= SEED_BAND_MM))
                if len(ring) < MIN_RING_POINTS:
                    continue
                k_seed = int(ring[np.argmin(np.abs(rad[ring] - 0.5 * sum(RING_MM)))])
                if taken[k_seed]:
                    seeded.append(sn)
                    continue
                seed = X[k_seed]
                d2 = np.einsum("ij,ij->i", X - seed, X - seed)
                nb = np.flatnonzero(d2 <= float(detection.local_radius_mm) ** 2)
                if len(nb) < int(detection.min_neighbor_points):
                    part.refused.setdefault(s, f"too few points at {sn} ({len(nb)})")
                    continue
                try:
                    idx, pl = pick_plane_region(X, seed, nb, detection)
                except (ValueError, RuntimeError) as e:
                    part.refused.setdefault(s, f"the pick at {sn} failed ({e})")
                    continue
                nrm = np.asarray(pl.normal, dtype=np.float64)
                nrm /= np.linalg.norm(nrm)
                ang = float(np.degrees(np.arccos(min(1.0, abs(float(nrm @ n))))))
                if ang > SAME_FACE_DEG:
                    part.refused.setdefault(s, f"the pick at {sn} is {ang:.1f}° off the stickers' plane")
                    continue
                taken[np.asarray(idx, dtype=np.int64)] = True
                seeded.append(sn)
            if not taken.any():
                continue
            for j in range(len(part_names)):  # the stickers and their rims are not the face
                taken &= np.hypot(pu - qu[j], pv - qv[j]) >= RING_MM[0]
            sel = np.flatnonzero(taken)
            member = _member(s, crop, sel, transforms[s], n)
            if member is not None:
                part.members[s] = member
                part.seeds[s] = seeded
                part.refused.pop(s, None)
                side.append(float(np.sign((transforms[s][:3, 3] - c) @ n)))
        if side and sum(side) < 0:
            part.normal = -n
        parts.append(part)
    note = "" if len(parts) == 1 else (f"{head}: the stickers are on {len(parts)} faces of different heights: "
                                       + "; ".join(f"{p.name}: {', '.join(p.stickers)}" for p in parts))
    return GroupResult(head, parts, note)


def _member(scan: str, crop, sel: np.ndarray, T: np.ndarray, n_world: np.ndarray):
    """A scan's pick (rows ``sel`` of its crop) as a Measure group's plane in its own frame (normal towards
    the scanner, the scan's origin)."""
    from cloudet.registration.measure_pick import MIN_PICK_POINTS, PickMember, fit_member_plane

    if len(sel) < MIN_PICK_POINTS:
        return None
    local = crop.exported()[sel]
    toward = -local.mean(axis=0)  # the scanner at the scan's origin
    plane = fit_member_plane(local, toward, "stickers")
    return PickMember(scan, np.asarray(crop.index)[sel].astype(np.int64), plane, local)


def _reader(root, transforms):
    from cloudet.registration.block_cache import load_blocks
    from cloudet.registration.face_gap import read_slab
    from cloudet.registration.scans import scan_cloud_path

    def read(scan, origin, n, u, v, us, vs, band):
        path = scan_cloud_path(Path(root), scan)
        return read_slab(path, scan, transforms[scan], origin, n, u, v, us, vs, band, load_blocks(root, scan, path))
    return read
