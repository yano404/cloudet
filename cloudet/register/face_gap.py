"""Select a face and compare how the placed scans see it."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np

from cloudet.core.plane_pick_candidates import PickParams
from cloudet.core.pose_uncertainty import PoseCovariance
from cloudet.data.pose_files import project_pose
from cloudet.data.settings import load_settings
from cloudet.surfaces.constants import GAP_MAX_CUBE_MM as MAX_CUBE_MM
from cloudet.surfaces.face_collection import (
    FaceCollection, FaceSeed, RegionOptions, WORKERS, collect_face_regions, ordered_scan_results, time_call,
)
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
    regions = options.regions
    seed = replace(seed, point=np.asarray(seed.point, dtype=np.float64))
    cache = CropCache(exact_blocks=True) if cache is None else cache
    cache.begin()
    say = progress or (lambda _text: None)
    collection = collect_face_regions(
        root, seed, scans, transforms=transforms, detection=fit.detection, cache=cache,
        options=regions, previous=previous, progress=say,
    )
    scan_order = [seed.scan, *(name for name in scans if name != seed.scan)]
    say("comparing the scans on the face ...")
    seen = _face_points(root, scan_order, collection, cache, transforms, regions)
    sampled_face = replace(collection.face, band_mm=regions.band_mm)
    compared, gaps = compare_scans(sampled_face, seen, pose=placement.covariance,
                                   face_gap_surface_sigma_mm=fit.surface_sigma_mm, face_gap_block_mm=fit.block_mm)
    gaps = _reported_gaps(compared, gaps, scan_order, collection)
    return compared, gaps, {
        "crop_points": cache.points(), "crop_bytes": cache.nbytes(), "crops": cache.sizes(),
        "skipped": collection.skipped, "screen": collection.shown_counts, "read": collection.readings,
        "seconds": collection.timings,
        "regions": {scan: gap.summary["region"] for scan, gap in gaps.items() if "region" in gap.summary},
        "refused": dict(compared.refused), "rounds": collection.rounds,
    }


def _face_points(root, scan_order, collection: FaceCollection, cache, transforms, options: RegionOptions):
    """Take each scan's picked region or, if needed, its points within the face's band."""
    face = collection.face
    base = face.base if face.base is not None else face
    seed_scan, *others = scan_order
    seen = {seed_scan: (face.uvh, np.asarray(base.index), "pick", base.mad_um)}
    band_scans = []
    for name in others:
        if name in face.regions:
            region = face.regions[name]
            seen[name] = (region.uvh, np.asarray(region.index), "pick", region.mad_um)
        elif name in collection.examined:
            band_scans.append(name)

    def prepare_band(name):
        transform = transforms[name]
        crop = time_call(collection.timings, f"read {name} (face)", cache.get_face, root, name, transform, face,
                         options.cube_mm, band_mm=options.band_mm)
        collection.readings.setdefault(name, crop.via)
        return partial(time_call, collection.timings, f"points {name}", _face_band, face, crop, transform, options.band_mm)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        bands = ordered_scan_results(pool, band_scans, prepare_band)
        for name, (uvh, indices) in zip(band_scans, bands):
            seen[name] = (uvh, indices, "band", None)
    return {name: seen[name] for name in scan_order if name in seen}


def _reported_gaps(face, gaps, scan_order, collection: FaceCollection):
    """Explain which shown scans supplied gaps, preserving the order of the scans."""
    for scan in scan_order[1:]:
        if scan in collection.skipped or scan in gaps:
            if scan in gaps and scan in face.refused:
                gaps[scan].summary["region_note"] = face.refused[scan]
            continue
        gaps[scan] = Gap(scan, np.full(len(face.bins_i), np.nan), np.full(len(face.bins_i), np.nan),
                         np.zeros((0, 3)), np.zeros(0, dtype=np.int64), {
                             "n_bins": 0, "few_bins": True, "n_points": 0,
                             "note": "this scan does not see this face", "screened": collection.shown_counts.get(scan, 0),
                         })
    for scan, shown_count in collection.shown_counts.items():
        if scan in gaps:
            gaps[scan].summary["screened"] = shown_count
    return {scan: gaps[scan] for scan in scan_order if scan in gaps}


def _face_band(face, crop, transform, band_mm):
    return band_points(face, crop.registered(transform), crop.index, band_mm=band_mm)
