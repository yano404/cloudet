"""Collect the connected parts of a face from the placed scans."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from traceback import clear_frames

from numpy.typing import ArrayLike

from cloudet.data.constants import REVIEW_BAND_MM, SAME_PLANE_DEG, SAME_PLANE_MM
from cloudet.core.picking import PickParams
from cloudet.surfaces.constants import GAP_CUBE_MM, GAP_SCREEN_MIN
from cloudet.surfaces.face_consensus import CommonFace
from cloudet.surfaces.face_crops import prepare_pick_slab
from cloudet.surfaces.face_sampling import (
    OverlapFaceSamples, RegionRefused, pick_face, region_in_face_frame, scan_region, seen_count,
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

    face: OverlapFaceSamples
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


def _run_scan_task(prepared):
    """Release a task's arguments before the executor marks its future complete."""
    try:
        return prepared.pop()()
    except BaseException as error:
        clear_frames(error.__traceback__)
        raise


def ordered_scan_results(pool, scans, prepare):
    """Prepare at most one crop per job slot and yield results in scan order."""
    remaining = iter(enumerate(scans))
    pending, finished = {}, {}
    failed = False

    def submit_next():
        entry = next(remaining, None)
        if entry is not None:
            index, scan = entry
            pending[pool.submit(_run_scan_task, [prepare(scan)])] = index

    for _ in range(WORKERS):
        submit_next()
    for index in range(len(scans)):
        while index not in finished:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                finished[pending.pop(future)] = future
                failed = failed or future.exception() is not None
            if not failed:
                for _ in completed:
                    submit_next()
        yield finished.pop(index).result()


def _seed_face(crop, seed: FaceSeed, transform, detection: PickParams, cube_mm):
    """Pick the first face from the seed's crop in its registered placement."""
    return pick_face(crop.registered(transform), crop.index, seed.point, seed.direction, seed.up, detection,
                     scan=seed.scan, crop_centre=crop.centre, cube_mm=cube_mm)


def _pick_region(face, crop, transform, seed, detection, scan, tolerance):
    return scan_region(face, crop.registered(transform), crop.index, seed, detection, scan=scan,
                       same_mm=tolerance[0], same_deg=tolerance[1])


def collect_face_regions(root, seed: FaceSeed, scans, *, transforms, detection: PickParams, cache,
                         options: RegionOptions = RegionOptions(), previous: OverlapFaceSamples | None = None, progress=None):
    """Pick the seed scan, then add every visible scan supporting that region."""
    say = progress or (lambda _text: None)
    seed_scan = seed.scan
    cube_mm = options.cube_mm
    skipped, shown_counts, readings, timings = {}, {}, {}, {}
    other_scans = [name for name in scans if name != seed_scan]
    if previous is None:
        seed_transform = transforms[seed_scan]
        say(f"reading {seed_scan} around the pick ...")
        crop = time_call(timings, f"read {seed_scan}", cache.get, root, seed_scan, seed_transform, seed.point, cube_mm)
        readings[seed_scan] = crop.via
        say(f"picking the face on {seed_scan} ...")
        base = time_call(timings, "face", _seed_face, crop, seed, seed_transform, detection, cube_mm)
        del crop
        regions, refused = {}, {}
    else:
        base = previous.base if previous.base is not None else previous
        regions = {s: region_in_face_frame(r, previous, base) for s, r in previous.regions.items()}  # kept in base's u, v, h
        refused = dict(previous.refused)
    shown = set(other_scans)
    regions = {s: r for s, r in regions.items() if s in shown}  # a scan no longer shown leaves the range
    refused = {s: why for s, why in refused.items() if s in shown}
    tried = {s: len(regions) for s in refused}  # how many picks the face had when the scan was last tried

    consensus = CommonFace(base, seed.direction, seed.up)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        # A scan may join in a later round once an intervening scan extends the region.
        current_face = consensus.build(regions, refused) if regions else base
        prepare_slabs, attempted, rounds = {}, [], 0
        for scan in other_scans:
            if scan not in transforms:
                skipped[scan] = "not registered"
        for rounds in range(1, len(other_scans) + 2):
            pending = []
            for scan in other_scans:
                if scan not in transforms or scan in regions or tried.get(scan, -1) >= len(regions):
                    continue
                if options.display is not None and scan in options.display:
                    shown_counts[scan] = seen_count(current_face, options.display[scan], band_mm=options.band_mm)
                    if shown_counts[scan] < options.screen_min:
                        continue  # not read (yet): its shown points miss the range so far
                if scan not in attempted:
                    attempted.append(scan)
                tried[scan] = len(regions)
                pending.append(scan)
                say(f"reading {scan} near the face (round {rounds}) ...")
                if scan not in prepare_slabs:
                    prepare_slabs[scan] = prepare_pick_slab(root, scan, transforms[scan], current_face, seed.point,
                                                           cube_mm=cube_mm, cache=cache)

            def prepare_pick(scan):
                read_label = f"read {scan} (round {rounds})" if scan in readings else f"read {scan}"
                return partial(_pick_from_slab, prepare_slabs[scan], current_face, transforms[scan], seed.point,
                               detection, scan, options.same_face, timings, read_label)

            picks = ordered_scan_results(pool, pending, prepare_pick)
            if not _adopt_regions(pending, picks, current_face, base, regions, refused, readings, rounds, say):
                break
            for scan in pending:
                if scan in regions:
                    del prepare_slabs[scan]
            current_face = consensus.build(regions, refused)

    selected = {name: regions[name] for name in other_scans if name in regions}
    face = consensus.build(selected, refused)
    examined = tuple(name for name in other_scans if name in attempted or name in refused and name in transforms)
    return FaceCollection(face, examined, readings, shown_counts, timings, skipped, rounds)


def _pick_from_slab(read, face, transform, seed, detection, scan, tolerance, timings, read_label):
    crop = time_call(timings, read_label, read)
    try:
        region = time_call(timings, f"pick {scan}", _pick_region, face, crop, transform, seed, detection, scan, tolerance)
    except RegionRefused as error:
        return crop.via, None, str(error)
    return crop.via, region, None


def _adopt_regions(scans, picks, current, base, regions, refused, readings, round_number, progress):
    """Keep every accepted scan in the same basis for the next round."""
    joined = False
    for index, scan in enumerate(scans, 1):
        progress(f"picking the face on the other scans (round {round_number}, {index}/{len(scans)}) ...")
        readings[scan], region, failure = next(picks)
        if failure is not None:
            refused[scan] = failure
            continue
        try:
            regions[scan] = region_in_face_frame(region, current, base)
            refused.pop(scan, None)
            joined = True
        except RegionRefused as error:
            refused[scan] = str(error)
    return joined
