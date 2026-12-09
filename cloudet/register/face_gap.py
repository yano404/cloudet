"""Compare the scans that see a picked face in registration."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cloudet.data.pose_files import PoseSnapshot

from cloudet.register.constants import (
    FEW_BINS,
    GAP_CUBE_MM as CUBE_MM,
    GAP_MAX_CUBE_MM as MAX_CUBE_MM,
    GAP_MIN_POINTS as MIN_POINTS,
    GAP_SCREEN_MIN as SCREEN_MIN,
    GAP_SHOWN_POINTS as SHOWN_POINTS,
    PLANE_STEPS_UM,
    SECTION_BAND_MM,
    SECTION_SMOOTH_MM as SMOOTH_MM,
    ZOOMS,
)
from cloudet.data.constants import REVIEW_BAND_MM as BAND_MM
from cloudet.data.constants import SAME_PLANE_DEG as SAME_FACE_DEG, SAME_PLANE_MM as SAME_FACE_MM
from cloudet.data.scans import scan_cloud_path

__all__ = ["CUBE_MM", "CropCache", "Face", "Gap", "Region", "RegionRefused", "common_face", "compare_scans", "scan_heights", "scan_region", "spread_per_bin", "PointSection", "band_points", "datum_words",
           "face_gap_project", "gap_summary", "local_normals_exact",
           "line_extent", "scan_plane",
           "height_range", "moving_median", "pick_face", "shown_points", "point_section", "seen_count", "step_line", "thin", "words",
           "ZOOMS"]


# (a face is a small box of bins and voxels: indexing it beats sorting millions of keys; the normals are
# those of local_normals_exact, which they fall back to when the box is large)


from cloudet.register.face_comparison import Gap, compare_scans, gap_summary, spread_per_bin
from cloudet.register.face_crops import Crop, CropCache, read_crop, read_pick_slab, read_slab
from cloudet.register.face_descriptions import (
    height_words,
    words,
)
from cloudet.register.face_plot import (
    _draw_section,
    default_colour,
    legend_entries,
    legend_rows,
    save_pictures,
)
from cloudet.register.face_sampling import (
    Face,
    Region,
    RegionRefused,
    _bin_medians_dense,
    _in_frame,
    _local_normals_ok_dense,
    band_points,
    common_face,
    datum_words,
    local_normals_exact,
    pick_face,
    scan_heights,
    scan_plane,
    scan_region,
    seen_count,
)
from cloudet.register.face_sections import (
    PointSection,
    height_range,
    line_extent,
    moving_median,
    plane_step_um,
    point_section,
    shown_points,
    step_line,
    thin,
)


def face_gap_project(root: str | Path, scan: str, x_reg, view_dir, view_up, scans, *, cache: CropCache | None = None,
                     cube_mm: float = CUBE_MM, face: Face | None = None, gaps: dict | None = None,
                     display: dict | None = None, screen_min: int = SCREEN_MIN, progress=None,
                     max_cube_mm: float = MAX_CUBE_MM, transforms: dict | None = None, same_face=None,
                     band_mm: float = BAND_MM, snapshot: PoseSnapshot | None = None):
    """:func:`_face_gap_once`; a new face whose pick reaches the cube's faces (``beyond``) is read again in a
    cube twice as large (up to ``max_cube_mm``): a face over 1.5 m is taken whole up to that size.
    ``info["cube_mm"]``: the cube used. ``transforms``: scans placed otherwise than the registration in use
    (e.g. one placed by an overlap's ICP alone; the predicted 1σ stay the snapshot's)."""
    if transforms is not None and snapshot is None:
        raise ValueError("alternate scan placements require the pose snapshot they were made from")
    if face is not None:  # a face reused (a scan checked later): read as it was first (review 5)
        cube_mm = float(face.cube_mm)
    while True:
        out = _face_gap_once(root, scan, x_reg, view_dir, view_up, scans, cache=cache, cube_mm=cube_mm, face=face,
                             gaps=gaps, display=display, screen_min=screen_min, progress=progress,
                             transforms=transforms, same_face=same_face, band_mm=band_mm, snapshot=snapshot)
        new, _gaps, info = out
        info["cube_mm"] = cube_mm
        if face is not None or not new.beyond or cube_mm * 2 > max_cube_mm + 1e-9:
            return out
        cube_mm *= 2
        if progress is not None:
            progress(f"the face reaches the cube's faces: reading a {cube_mm / 1000:g} m cube ...")


def _face_gap_once(root: str | Path, scan: str, x_reg, view_dir, view_up, scans, *, cache: CropCache | None = None,
                   cube_mm: float = CUBE_MM, face: Face | None = None, gaps: dict | None = None,
                   display: dict | None = None, screen_min: int = SCREEN_MIN, progress=None,
                   transforms: dict | None = None, same_face=None, band_mm: float = BAND_MM,
                   snapshot: PoseSnapshot | None = None):
    """The face at x and every shown scan alike on it (read only).

    The scan the pick landed on (``scan``) gives only the seed: Mark's pick on its points (P, u, v
    provisional). Every other shown, registered scan whose display points see that pick
    (:func:`seen_count`; all of them without ``display``) is read within ±10 mm of P about the pick
    (:func:`read_pick_slab`, not held) and picked there (:func:`scan_region`). The face is then every
    scan's alike (:func:`common_face`: P the mean of the picks' planes, the range their union) and
    each scan is compared with the others (:func:`compare_scans`): from its pick's points, or (a read
    scan without a pick) from its band points over the range; a scan whose display points miss the
    face is not read. ``face``: an earlier call's face (same pick): its picks are reused, only new
    scans are read and picked. ``gaps``: not used (kept for callers). ``progress(text)``: each step.
    Returns (face, {scan: Gap} in the order of ``scan`` then ``scans``, info: {"crop_points",
    "crop_bytes", "skipped", "screen", "read", "regions", "refused", "seconds"})."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from cloudet.data.store import load_settings
    from cloudet.data.pose_files import project_pose

    root = Path(root)
    settings = load_settings(root)
    det, reg = settings.detection, settings.registration
    pose = project_pose(root) if snapshot is None else snapshot.pose
    T = pose.transforms if not transforms else {**pose.transforms, **transforms}
    if scan not in T:
        raise ValueError(f"{scan} is not in the registration")
    cache = CropCache() if cache is None else cache
    cache.begin()
    x = np.asarray(x_reg, dtype=np.float64)
    say = progress or (lambda _text: None)
    skipped, screen, read, secs = {}, {}, {}, {}
    rounds = 0
    others = [s for s in scans if s != scan]
    surface_sigma, block = float(reg.face_gap_surface_sigma_mm), float(reg.face_gap_block_mm)
    same_mm, same_deg = same_face if same_face is not None else (SAME_FACE_MM, SAME_FACE_DEG)

    if face is None:
        t0 = time.perf_counter()
        say(f"reading {scan} around the pick ...")
        crop_s = cache.get(root, scan, T[scan], x, cube_mm)
        read[scan] = crop_s.via
        secs[f"read {scan}"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        say(f"picking the face on {scan} ...")
        base = pick_face(crop_s.registered(T[scan]), crop_s.index, x, view_dir, view_up, det, scan=scan,
                         crop_centre=crop_s.centre, cube_mm=cube_mm)
        from dataclasses import replace as _replace

        base = _replace(base, cube_mm=float(cube_mm))
        secs["face"] = time.perf_counter() - t1
        regions, refused = {}, {}
    else:
        base = face.base if face.base is not None else face
        regions = {s: _in_frame(r, face, base) for s, r in face.regions.items()}  # kept in base's u, v, h
        refused = dict(face.refused)
    shown = set(others)
    regions = {s: r for s, r in regions.items() if s in shown}  # a scan no longer shown leaves the range
    refused = {s: why for s, why in refused.items() if s in shown}
    tried = {s: len(regions) for s in refused}  # how many picks the face had when the scan was last tried

    with ThreadPoolExecutor(max_workers=4) as pool:

        def timed(name, fn, *a, **k):
            def run():
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    secs[name] = time.perf_counter() - t
            return pool.submit(run)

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
                if display is not None and s in display:
                    screen[s] = seen_count(cur, display[s], band_mm=band_mm)
                    if screen[s] < screen_min:
                        continue  # not read (yet): its shown points miss the range so far
                if s not in todo:
                    todo.append(s)
                tried[s] = len(regions)
                if s not in slabs:  # read once: ±10 mm of P about the pick (P moves little as scans join)
                    t = time.perf_counter()
                    say(f"reading {s} near the face (round {rounds}) ...")
                    slabs[s] = read_pick_slab(root, s, T[s], cur, x, cube_mm=cube_mm, use_blocks=cache.use_blocks,
                                              read_only=cache.read_only)
                    read[s] = slabs[s].via
                    secs[f"read {s}"] = time.perf_counter() - t
                f = cur
                picks[s] = timed(f"pick {s}", lambda c, Ts, name, f=f: scan_region(f, c.registered(Ts), c.index, x, det,
                                                                                  scan=name, same_mm=same_mm,
                                                                                  same_deg=same_deg), slabs[s], T[s], s)
            joined = []
            for k, (s, fut) in enumerate(picks.items(), 1):
                say(f"picking the face on the other scans (round {rounds}, {k}/{len(picks)}) ...")
                try:
                    regions[s] = _in_frame(fut.result(), cur, base)
                    refused.pop(s, None)
                    joined.append(s)
                except RegionRefused as e:
                    refused[s] = str(e)
            if not joined:
                break
            cur = common_face(base, regions, refused, view_dir=view_dir, view_up=view_up)
        del slabs

        say("comparing the scans on the face ...")
        new = common_face(base, {s: regions[s] for s in others if s in regions}, refused,
                          view_dir=view_dir, view_up=view_up)
        for s in others:  # a scan read but not taken: compared through its band points (as before)
            if s in refused and s not in todo and s in T:
                todo.append(s)
        seen = {scan: (new.uvh, np.asarray(base.index), "pick", base.mad_um)}
        bands = {}
        for s in others:
            if s in new.regions:
                r = new.regions[s]
                seen[s] = (r.uvh, np.asarray(r.index), "pick", r.mad_um)
            elif s in todo:  # read, without its own pick: its points in the band over the range
                t = time.perf_counter()
                crop = cache.get_face(root, s, T[s], new, cube_mm, band_mm=band_mm)
                read.setdefault(s, crop.via)
                secs[f"read {s} (face)"] = time.perf_counter() - t
                bands[s] = timed(f"points {s}", lambda c, Ts: band_points(new, c.registered(Ts), c.index, band_mm=band_mm),
                                 crop, T[s])
        for s, fut in bands.items():
            uvh, idx = fut.result()
            seen[s] = (uvh, idx, "band", None)
    seen = {s: seen[s] for s in [scan] + others if s in seen}
    new, out = compare_scans(new, seen, pose=pose, face_gap_surface_sigma_mm=surface_sigma, face_gap_block_mm=block)
    for s in others:
        if s in skipped or s in out:
            if s in out and s in new.refused:
                out[s].summary["region_note"] = new.refused[s]
            continue
        out[s] = Gap(s, np.full(len(new.bins_i), np.nan), np.full(len(new.bins_i), np.nan), np.zeros((0, 3)),
                     np.zeros(0, dtype=np.int64), {"n_bins": 0, "few_bins": True, "n_points": 0,
                                                   "note": "this scan does not see this face",
                                                   "screened": screen.get(s, 0)})
    for s, n_seen in screen.items():
        if s in out:
            out[s].summary["screened"] = n_seen
    order = [scan] + [s for s in scans if s != scan and s in out]
    out = {s: out[s] for s in order if s in out}
    return new, out, {"crop_points": cache.points(), "crop_bytes": cache.nbytes(), "crops": cache.sizes(),
                      "skipped": skipped, "screen": screen, "read": read, "seconds": secs,
                      "regions": {s: out[s].summary["region"] for s in out if "region" in out[s].summary},
                      "refused": dict(new.refused), "rounds": rounds}


__all__ += ["FEW_BINS"]


# One colour per scan, the same in every picture (by the scan's place in the project's list).
