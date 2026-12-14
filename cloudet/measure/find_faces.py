"""Find the scan parts of named faces without editing their manual sources."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.data.face_acquisition import AcquiredFace, FaceAcquisition, adopt_cached_face_acquisition
from cloudet.data.files import capture_reads, project_reader, project_writer
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.core.calculation_errors import SurfaceExtractionRefused
from cloudet.core.plane_outline import outline
from cloudet.data.mark_assignment import mark_links
from cloudet.surfaces.mark_guides import MAX_OUTLINE_SAMPLES
from cloudet.measure.face_point_claims import FacePointClaims
from cloudet.measure.find_recording import FindRecording
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.measure.photogrammetry_seed import photogrammetry_seed
from cloudet.measure.pick_surface import surface_crops
from cloudet.surfaces.coarse_face_search import CoarseFaceSearch
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_solution import identify_adjustment


@dataclass(frozen=True)
class _Inputs:
    objects: object
    solution: str
    transforms: dict
    settings: object
    acquisition: AcquisitionInputs
    scans: tuple
    mark_indices: dict


def _read_inputs(root, records):
    objects = load_objects(root)
    if objects is None or not objects.faces():
        raise InvalidMeasurement("Create objects and faces in Register first.")
    scans = load_scans(root)
    snapshot = read_project_pose_snapshot(root, scans=scans)
    solution = identify_adjustment(root, "", snapshot.registration, records).identity
    settings = load_settings(root)
    acquisition = AcquisitionInputs.read(root, snapshot, objects, settings, scans=scans)
    transforms = snapshot.pose.transforms
    placed = tuple(scan.id for scan in scans.enabled() if scan.id in transforms)
    indices = {
        key: np.load(path, allow_pickle=False)
        for key, surface in acquisition.surfaces.items()
        if (path := surface.files.inliers.get(("plane", None))) is not None
    }
    return _Inputs(objects, solution, transforms, settings, acquisition, placed, indices)


def _mark_source(mark):
    return Source("mark", mark.scan, plane_id=mark.plane_id, plane=mark.plane, fingerprint=mark.fingerprint)


def _claim_sources(claims, identity, sources, mark_indices):
    for source in sources:
        rows = source.region
        if rows is None and source.kind == "mark":
            rows = mark_indices.get(source.mark_key)
        claims.add(identity, source.scan, rows)


def _find_points(inputs, seed, search, excluded_scans, cancelled, preview):
    rules = inputs.settings.rules
    collected, refusals, references = {}, {}, []
    pending = [scan for scan in inputs.scans if scan not in excluded_scans]
    band_mm, angle_mrad = rules.pick_same_face_mm, rules.pick_angle_mrad
    while pending and not cancelled():
        missed = []
        footprints = tuple(references)
        for scan in pending:
            if cancelled():
                break
            try:
                result = search.refine_surface(scan, seed, band_mm, angle_mrad, footprints)
            except SurfaceExtractionRefused as error:
                refusals[scan] = str(error)
                missed.append(scan)
                continue
            if result is None:
                missed.append(scan)
                continue
            collected[scan] = (result[1].index, result if preview else None)
            references.append(result[0])
        made_progress = len(missed) < len(pending)
        pending = missed
        if not made_progress:
            break
    # Other scans can provide the full outline before the bounded original-point search.
    for scan in pending:
        if cancelled():
            break
        try:
            result = search.refine_local_photo(scan, seed, band_mm, angle_mrad)
        except SurfaceExtractionRefused as error:
            refusals[scan] = str(error)
            continue
        if result is not None:
            collected[scan] = (result[1].index, result if preview else None)
    reasons = [f"{scan}: {error}" for scan, error in refusals.items()]
    return {scan: collected[scan] for scan in inputs.scans if scan in collected}, reasons


def _preview_outline(region, available):
    grown, scan_part = region
    retained = np.flatnonzero(np.isin(scan_part.index, available))
    samples = np.linspace(0, len(retained) - 1, min(len(retained), MAX_OUTLINE_SAMPLES), dtype=np.int64)
    return outline(grown.to_world(*scan_part.uvh[retained[samples]].T))


def _find_one(inputs, face, links, claims, search, cancelled, preview):
    marks = tuple(_mark_source(link) for link in links)
    names = tuple(name for name in face.photo if name in inputs.acquisition.photos and name not in face.excluded_photo)
    stickers = tuple(sorted({name for mark in links for name in mark.photo if name in face.photo}))
    try:
        seed = photogrammetry_seed([inputs.acquisition.photos[name] for name in names])
    except InvalidMeasurement as error:
        reason = str(error) if not marks else ""
        return AcquiredFace(marks, reason, stickers, names), {}
    marked_scans = {source.scan for source in (*face.sources, *marks) if source.kind == "mark"}
    regions, refusals = _find_points(inputs, seed, search, marked_scans, cancelled, preview)
    sources, outlines = [], {}
    limited = any(source.kind == "mark" for source in face.sources)
    for scan, (rows, region) in regions.items():
        available = claims.available(face.id, scan, rows)
        limited |= len(available) < len(rows)
        if len(available) >= MIN_SURFACE_POINTS:
            sources.append(Source("pick", scan, region=available))
            if region is not None:
                outlines[scan] = _preview_outline(region, available)
    reason = ""
    if not (marks or sources):
        if regions:
            reason = "taken by another face"
        else:
            reason = next(iter(refusals), "not found in any scan")
    return AcquiredFace((*marks, *sources), reason, stickers, names, limited_by_assignments=limited), outlines


def find_faces(root, *, cancelled, progress, found=None, solution=None, reuse=False):
    """Acquire all faces in the active adjustment and save one complete result."""
    root = Path(root).resolve()
    with project_reader(root), capture_reads(include_missing=True) as records:
        inputs = _read_inputs(root, records)
        if solution is not None and solution != inputs.solution:
            raise InvalidMeasurement("The adjustment changed before acquiring faces.")
        recording = FindRecording.capture_discovery(inputs.solution, inputs.objects, inputs.acquisition)
        retained = None
        if reuse:
            existing = recording.reusable(root)
            if existing is not None:
                return existing
            retained = recording.reusable(root, retained=True)
    if retained is not None:
        with project_writer(root):
            if cancelled():
                return None
            SurveyReadSet(root, records).require_current()
            adopt_cached_face_acquisition(root, inputs.solution, recording.key)
        return retained
    links, notices = mark_links(inputs.objects, (surface.mark for surface in inputs.acquisition.surfaces.values()))
    claims = FacePointClaims()
    pairs = inputs.objects.faces()
    for owner, face in pairs:
        sources = (*face.sources, *map(_mark_source, links[face.id]))
        _claim_sources(claims, face.id, sources, inputs.mark_indices)
    crops = surface_crops(cancelled)
    results = {}
    progress(0, len(pairs))
    search = CoarseFaceSearch(root, inputs.transforms, inputs.settings.detection, crops)
    for index, (owner, face) in enumerate(pairs, 1):
        if cancelled():
            return None
        try:
            result, outlines = _find_one(inputs, face, links[face.id], claims, search, cancelled, found is not None)
            result = replace(result, inputs=inputs.acquisition.for_face(face))
        except InterruptedError:
            if cancelled():
                return None
            raise
        results[face.id] = result
        _claim_sources(claims, face.id, result.sources, inputs.mark_indices)
        if found is not None and not cancelled():
            found(face.id, result, outlines)
        progress(index, len(pairs))
    acquisition = FaceAcquisition(inputs.solution, results, notices, recording.versions.ownership, recording.key)
    with project_writer(root):
        if cancelled():
            return None
        SurveyReadSet(root, records).require_current()
        recording.publish_acquisition(root, acquisition, explicit=not reuse)
    return acquisition
