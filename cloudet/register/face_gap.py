"""Select a face and compare how the placed scans see it."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from cloudet.core.plane_pick_candidates import PickParams
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.pose_files import project_pose
from cloudet.data.settings import load_settings
from cloudet.surfaces.constants import GAP_MAX_CUBE_MM as MAX_CUBE_MM
from cloudet.surfaces.face_collection import FaceSeed, RegionOptions, WORKERS, collect_face_regions, time_call
from cloudet.register.face_comparison import Gap, compare_scans
from cloudet.surfaces.face_crops import CropCache
from cloudet.surfaces.face_sampling import OverlapFaceSamples, band_points


@dataclass(frozen=True)
class FaceGapFit:
    """Capture the plane fitting and uncertainty values used by a comparison."""

    detection: PickParams
    surface_sigma_mm: float
    block_mm: float

    @classmethod
    def from_settings(cls, settings, compute_backend=None):
        """Resolve the effective fitting settings for the chosen backend."""
        detection = settings.detection
        if compute_backend is not None:
            detection = detection.on_device(compute_backend)
        params = settings.registration
        return cls(detection, params.face_gap_surface_sigma_mm, params.face_gap_block_mm)


@dataclass(frozen=True)
class FaceGapOptions:
    """Set the face search limits and the fitting backend."""

    regions: RegionOptions = RegionOptions()
    max_cube_mm: float = MAX_CUBE_MM
    compute_backend: str | None = None
    fit: FaceGapFit | None = None


@dataclass(frozen=True)
class ReviewPlacement:
    """Keep the pose covariance tied to the placements used for the comparison."""

    transforms: dict[str, np.ndarray]
    covariance: PoseCovariance | None


def face_gap_project(root: str | Path, seed: FaceSeed, scans, *, options: FaceGapOptions = FaceGapOptions(),
                     cache: CropCache | None = None, previous: OverlapFaceSamples | None = None,
                     placement: ReviewPlacement | None = None, progress=None):
    """Compare a face across the chosen scans, increasing the crop until it fits."""
    root = Path(root)
    if options.fit is None:
        options = replace(options, fit=FaceGapFit.from_settings(load_settings(root), options.compute_backend))
    region_options = options.regions
    cube_mm = region_options.cube_mm if previous is None else float(previous.cube_mm)
    while True:
        region_options = replace(region_options, cube_mm=cube_mm)
        result = _face_gap_once(root, seed, scans, options=replace(options, regions=region_options),
                                cache=cache, previous=previous, placement=placement, progress=progress)
        compared, _gaps, info = result
        info["cube_mm"] = cube_mm
        if previous is not None or not compared.beyond or cube_mm * 2 > options.max_cube_mm + 1e-9:
            return result
        cube_mm *= 2
        if progress is not None:
            progress(f"the face reaches the cube's faces: reading a {cube_mm / 1000:g} m cube ...")


def _face_gap_once(root, seed, scans, *, options, cache, previous, placement, progress):
    """Collect points on the face and compare the scans over the common bins."""
    if placement is None:
        pose = project_pose(root)
        placement = ReviewPlacement(pose.transforms, pose)
    transforms = placement.transforms
    if seed.scan not in transforms:
        raise ValueError(f"{seed.scan} is not in the registration")
    fit = options.fit
    options = options.regions
    scan = seed.scan
    seed = replace(seed, point=np.asarray(seed.point, dtype=np.float64))
    cache = CropCache() if cache is None else cache
    cache.begin()
    say = progress or (lambda _text: None)
    collection = collect_face_regions(
        root, seed, scans, transforms=transforms, detection=fit.detection, cache=cache,
        options=options, previous=previous, progress=say,
    )
    new = collection.face
    skipped, screen, read, secs = collection.skipped, collection.shown_counts, collection.readings, collection.timings
    others = [name for name in scans if name != scan]
    say("comparing the scans on the face ...")
    seen = _face_points(root, scan, others, collection, cache, transforms, options.cube_mm, options.band_mm)
    new, out = compare_scans(new, seen, pose=placement.covariance, face_gap_surface_sigma_mm=fit.surface_sigma_mm,
                             face_gap_block_mm=fit.block_mm)
    out = _reported_gaps(new, out, scan, scans, others, skipped, screen)
    return new, out, {"crop_points": cache.points(), "crop_bytes": cache.nbytes(), "crops": cache.sizes(),
                      "skipped": skipped, "screen": screen, "read": read, "seconds": secs,
                      "regions": {s: out[s].summary["region"] for s in out if "region" in out[s].summary},
                      "refused": dict(new.refused), "rounds": collection.rounds}



def _face_points(root, scan, others, collection, cache, transforms, cube_mm, band_mm):
    """Take each scan's picked region or, if needed, its points within the face's band."""
    new = collection.face
    read, secs = collection.readings, collection.timings
    base = new.base if new.base is not None else new
    seen = {scan: (new.uvh, np.asarray(base.index), "pick", base.mad_um)}
    bands = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for name in others:
            if name in new.regions:
                region = new.regions[name]
                seen[name] = (region.uvh, np.asarray(region.index), "pick", region.mad_um)
            elif name in collection.examined:
                started = perf_counter()
                crop = cache.get_face(root, name, transforms[name], new, cube_mm, band_mm=band_mm)
                read.setdefault(name, crop.via)
                secs[f"read {name} (face)"] = perf_counter() - started
                bands[name] = pool.submit(time_call, secs, f"points {name}", _face_band, new, crop, transforms[name], band_mm)
        for name, task in bands.items():
            uvh, indices = task.result()
            seen[name] = (uvh, indices, "band", None)
    return {name: seen[name] for name in [scan] + others if name in seen}


def _reported_gaps(new, out, scan, scans, others, skipped, screen):
    """Explain which shown scans supplied gaps, preserving the order of the scans."""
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
    return {s: out[s] for s in order if s in out}


def _face_band(face, crop, transform, band_mm):
    return band_points(face, crop.registered(transform), crop.index, band_mm=band_mm)
