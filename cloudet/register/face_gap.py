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
from cloudet.register.face_collection import WORKERS, collect_face_regions, time_call
from cloudet.register.face_crops import Crop, CropCache, read_slab
from cloudet.register.face_descriptions import (
    height_words,
    words,
)
from cloudet.register.face_plot import (
    legend_entries,
    legend_rows,
    save_pictures,
)
from cloudet.register.face_sampling import (
    Face,
    Region,
    RegionRefused,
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

    from cloudet.data.settings import load_settings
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
    say = progress or (lambda _text: None)
    collection = collect_face_regions(
        root, scan, np.asarray(x_reg, dtype=np.float64), view_dir, view_up, scans, transforms=T,
        detection=det, cache=cache, cube_mm=cube_mm, face=face, display=display, screen_min=screen_min,
        band_mm=band_mm, same_face=(SAME_FACE_MM, SAME_FACE_DEG) if same_face is None else same_face, progress=say,
    )
    new = collection.face
    skipped, screen, read, secs = collection.skipped, collection.shown_counts, collection.readings, collection.timings
    others = [name for name in scans if name != scan]
    base = new.base if new.base is not None else new
    say("comparing the scans on the face ...")
    seen = {scan: (new.uvh, np.asarray(base.index), "pick", base.mad_um)}
    bands = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for name in others:
            if name in new.regions:
                region = new.regions[name]
                seen[name] = (region.uvh, np.asarray(region.index), "pick", region.mad_um)
            elif name in collection.examined:
                started = time.perf_counter()
                crop = cache.get_face(root, name, T[name], new, cube_mm, band_mm=band_mm)
                read.setdefault(name, crop.via)
                secs[f"read {name} (face)"] = time.perf_counter() - started
                bands[name] = pool.submit(time_call, secs, f"points {name}", _face_band, new, crop, T[name], band_mm)
        for name, task in bands.items():
            uvh, indices = task.result()
            seen[name] = (uvh, indices, "band", None)
    seen = {s: seen[s] for s in [scan] + others if s in seen}
    new, out = compare_scans(new, seen, pose=pose, face_gap_surface_sigma_mm=reg.face_gap_surface_sigma_mm,
                             face_gap_block_mm=reg.face_gap_block_mm)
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
                      "refused": dict(new.refused), "rounds": collection.rounds}


__all__ += ["FEW_BINS"]


# One colour per scan, the same in every picture (by the scan's place in the project's list).

def _face_band(face, crop, transform, band_mm):
    return band_points(face, crop.registered(transform), crop.index, band_mm=band_mm)
