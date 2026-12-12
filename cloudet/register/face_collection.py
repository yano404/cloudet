"""Collect the connected parts of a face from the placed scans."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter

from numpy.typing import ArrayLike

from cloudet.data.constants import REVIEW_BAND_MM, SAME_PLANE_DEG, SAME_PLANE_MM
from cloudet.core.picking import PickParams
from cloudet.register.constants import GAP_CUBE_MM, GAP_SCREEN_MIN
from cloudet.register.face_crops import read_pick_slab
from cloudet.register.face_sampling import (
    Face, RegionRefused, common_face, pick_face, region_in_face_frame, scan_region, seen_count,
)


WORKERS = 4


@dataclass(frozen=True)
class FaceSeed:
    """Identify the picked point and camera orientation in the registered frame."""

    scan: str
    point: ArrayLike
    direction: ArrayLike
    up: ArrayLike


@dataclass(frozen=True)
class RegionOptions:
    """Choose the crop, screening and plane agreement for a face search."""

    cube_mm: float = GAP_CUBE_MM
    display: dict | None = None
    screen_min: int = GAP_SCREEN_MIN
    band_mm: float = REVIEW_BAND_MM
    same_face: tuple[float, float] = (SAME_PLANE_MM, SAME_PLANE_DEG)


@dataclass(frozen=True)
class FaceCollection:
    """The shared face and the scans examined while extending its region."""

    face: Face
    examined: tuple[str, ...]
    readings: dict
    shown_counts: dict
    timings: dict
    skipped: dict
    rounds: int


def time_call(timings, name, call, *args, **options):
    """Record elapsed time for a scan operation, including refusals."""
    start = perf_counter()
    try:
        return call(*args, **options)
    finally:
        timings[name] = perf_counter() - start


def _seed_face(root, scan, position, direction, up, transform, detection, cache, cube_mm,
               readings, timings, progress):
    progress(f"reading {scan} around the pick ...")
    crop = time_call(timings, f"read {scan}", cache.get, root, scan, transform, position, cube_mm)
    readings[scan] = crop.via
    progress(f"picking the face on {scan} ...")
    def pick():
        return pick_face(crop.registered(transform), crop.index, position, direction, up, detection, scan=scan,
                         crop_centre=crop.centre, cube_mm=cube_mm)

    return replace(time_call(timings, "face", pick), cube_mm=float(cube_mm))


def _pick_region(face, crop, transform, seed, detection, scan, tolerance):
    return scan_region(face, crop.registered(transform), crop.index, seed, detection, scan=scan,
                       same_mm=tolerance[0], same_deg=tolerance[1])


def collect_face_regions(root, seed: FaceSeed, scans, *, transforms, detection: PickParams, cache,
                         options: RegionOptions = RegionOptions(), previous: Face | None = None, progress=None):
    """Pick the seed scan, then add every visible scan supporting that region."""
    say = progress or (lambda _text: None)
    scan, x, view_dir, view_up = seed.scan, seed.point, seed.direction, seed.up
    cube_mm = options.cube_mm
    det, T = detection, transforms
    skipped, screen, read, secs = {}, {}, {}, {}
    others = [name for name in scans if name != scan]
    if previous is None:
        base = _seed_face(root, scan, x, view_dir, view_up, T[scan], det, cache, cube_mm, read, secs, say)
        regions, refused = {}, {}
    else:
        base = previous.base if previous.base is not None else previous
        regions = {s: region_in_face_frame(r, previous, base) for s, r in previous.regions.items()}  # kept in base's u, v, h
        refused = dict(previous.refused)
    shown = set(others)
    regions = {s: r for s, r in regions.items() if s in shown}  # a scan no longer shown leaves the range
    refused = {s: why for s, why in refused.items() if s in shown}
    tried = {s: len(regions) for s in refused}  # how many picks the face had when the scan was last tried

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:

        # The range grows with every scan taken: each round, every shown scan not yet in is screened
        # against the union of the picks so far and picked from a seed on it (within 3 mm of the current P);
        # P and the range are made again, until no scan joins. Whichever scan's point was pressed, a
        # connected face ends with the same scans (each pick is the scan's whole connected face there).
        cur = common_face(base, regions, refused, view_dir=view_dir, view_up=view_up) if regions else base
        slabs, todo, rounds = {}, [], 0
        for s in others:
            if s not in T:
                skipped[s] = "not registered"
        for rounds in range(1, len(others) + 2):
            picks = {}
            for s in others:
                if s not in T or s in regions or tried.get(s, -1) >= len(regions):
                    continue
                if options.display is not None and s in options.display:
                    screen[s] = seen_count(cur, options.display[s], band_mm=options.band_mm)
                    if screen[s] < options.screen_min:
                        continue  # not read (yet): its shown points miss the range so far
                if s not in todo:
                    todo.append(s)
                tried[s] = len(regions)
                if s not in slabs:  # read once: ±10 mm of P about the pick (P moves little as scans join)
                    t = perf_counter()
                    say(f"reading {s} near the face (round {rounds}) ...")
                    slabs[s] = read_pick_slab(root, s, T[s], cur, x, cube_mm=cube_mm, cache=cache)
                    read[s] = slabs[s].via
                    secs[f"read {s}"] = perf_counter() - t
                picks[s] = pool.submit(time_call, secs, f"pick {s}", _pick_region, cur, slabs[s], T[s],
                                       x, det, s, options.same_face)
            joined = []
            for k, (s, fut) in enumerate(picks.items(), 1):
                say(f"picking the face on the other scans (round {rounds}, {k}/{len(picks)}) ...")
                try:
                    regions[s] = region_in_face_frame(fut.result(), cur, base)
                    refused.pop(s, None)
                    joined.append(s)
                except RegionRefused as e:
                    refused[s] = str(e)
            if not joined:
                break
            cur = common_face(base, regions, refused, view_dir=view_dir, view_up=view_up)

    selected = {name: regions[name] for name in others if name in regions}
    new = common_face(base, selected, refused, view_dir=view_dir, view_up=view_up)
    examined = tuple(name for name in others if name in todo or name in refused and name in T)
    return FaceCollection(new, examined, read, screen, secs, skipped, rounds)
