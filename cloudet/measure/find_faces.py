"""Find the scan parts of named faces without editing their manual sources."""

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cloudet.data.face_acquisition import AcquiredFace, FaceAcquisition, load_face_acquisition, save_face_acquisition
from cloudet.data.files import capture_reads, json_digest, project_reader, project_writer
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.measure.face_guides import MAX_OUTLINE_SAMPLES, outline
from cloudet.measure.face_point_claims import FacePointClaims
from cloudet.measure.measurement_errors import InvalidMeasurement
from cloudet.measure.photogrammetry_seed import MIN_ACQUIRED_POINTS, photogrammetry_seed
from cloudet.measure.pick_surface import collect_connected_surface, surface_crops
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_solution import identify_adjustment
from cloudet.register.object_inputs_view import mark_planes, register_planes


@dataclass(frozen=True)
class _Inputs:
    objects: object
    solution: str
    transforms: dict
    settings: object
    acquisition: AcquisitionInputs
    scans: tuple
    marks: tuple
    mark_indices: dict


def _read_inputs(root, records):
    objects = load_objects(root)
    if objects is None or not objects.faces():
        raise InvalidMeasurement("Create objects and faces in Register first.")
    scans = load_scans(root)
    snapshot = read_project_pose_snapshot(root, scans=scans)
    solution = identify_adjustment(root, "", snapshot.registration, records).identity
    settings = load_settings(root)
    acquisition = AcquisitionInputs.read(root, snapshot, objects, settings)
    transforms = snapshot.pose.transforms
    placed = tuple(scan.id for scan in scans.enabled() if scan.id in transforms)
    marks = tuple(mark for mark in mark_planes(root, values=settings.rules) if mark.scan in transforms)
    records_by_scan = defaultdict(set)
    for mark in marks:
        records_by_scan[mark.scan].add(mark.plane_id)
    indices = {
        (scan, record.plane_id): np.load(path, allow_pickle=False)
        for scan, record in register_planes(root, plane_ids=records_by_scan, scans=scans)
        if (path := record.inliers.get(("plane", None))) is not None
    }
    return _Inputs(objects, solution, transforms, settings, acquisition, placed, marks, indices)


def mark_links(objects, marks):
    """Link only Mark planes whose paired stickers all name the same assigned face."""
    owners = {name: face.id for _, face in objects.faces() for name in face.photo if name not in face.excluded_photo}
    manual = {source.mark_key for _, face in objects.faces() for source in face.sources if source.kind == "mark"}
    by_face, ambiguous = defaultdict(list), []
    for mark in marks:
        if mark.key in manual:
            continue
        matching = {owners[name] for name in mark.photo if name in owners}
        if len(matching) == 1:
            by_face[next(iter(matching))].append(mark)
        elif len(matching) > 1:
            ambiguous.append(f"{mark.scan} › {mark.plane} has paired stickers on {len(matching)} faces.")
    return by_face, tuple(ambiguous)


def _mark_source(mark):
    return Source("mark", mark.scan, plane_id=mark.plane_id, plane=mark.plane, fingerprint=mark.fingerprint)


def _claim_sources(claims, identity, sources, mark_indices):
    for source in sources:
        rows = mark_indices.get(source.mark_key) if source.kind == "mark" else source.region
        claims.add(identity, source.scan, rows)


def _candidates(root, inputs, seed, crops):
    band_mm = inputs.settings.rules.pick_same_face_mm
    limits = seed.bounds(band_mm)
    cube_mm = float(np.max(limits[1] - limits[0])) + 2 * band_mm
    for scan in inputs.scans:
        transform = inputs.transforms[scan]
        crops.begin()
        crop = crops.get(root, scan, transform, cube_mm=cube_mm, need=limits)
        found = seed.candidate(scan, crop.registered(transform), band_mm)
        if found is not None:
            yield found


def _find_points(root, inputs, seed, crops, excluded_scans, cancelled, preview):
    rules = inputs.settings.rules
    collected = {}
    for candidate in _candidates(root, inputs, seed, crops):
        if candidate.scan in collected:
            continue
        if cancelled():
            break
        try:
            grown = collect_connected_surface(root, candidate, inputs.scans, inputs.transforms, inputs.settings, crops)
        except InvalidMeasurement:
            continue
        if not seed.agrees(grown, rules.pick_same_face_mm, rules.pick_angle_mrad):
            continue
        regions = {grown.scan: grown, **grown.regions}
        for scan, region in regions.items():
            if scan in excluded_scans or len(region.index) < MIN_ACQUIRED_POINTS:
                continue
            collected[scan] = (region.index, (grown, region) if preview else None)
    return collected


def _preview_outline(region, available):
    grown, scan_part = region
    retained = np.flatnonzero(np.isin(scan_part.index, available))
    samples = np.linspace(0, len(retained) - 1, min(len(retained), MAX_OUTLINE_SAMPLES), dtype=np.int64)
    return outline(grown.to_world(*scan_part.uvh[retained[samples]].T))


def _find_one(root, inputs, face, links, claims, crops, cancelled, preview):
    marks = tuple(_mark_source(link) for link in links)
    names = tuple(name for name in face.photo if name in inputs.acquisition.photos and name not in face.excluded_photo)
    stickers = tuple(sorted({name for mark in links for name in mark.photo if name in face.photo}))
    try:
        seed = photogrammetry_seed([inputs.acquisition.photos[name] for name in names])
    except InvalidMeasurement as error:
        reason = str(error) if not marks else ""
        return AcquiredFace(marks, reason, stickers, names), {}
    marked_scans = {source.scan for source in (*face.sources, *marks) if source.kind == "mark"}
    regions = _find_points(root, inputs, seed, crops, marked_scans, cancelled, preview)
    sources, outlines = [], {}
    for scan, (rows, region) in regions.items():
        available = claims.available(face.id, scan, rows)
        if len(available) >= MIN_ACQUIRED_POINTS:
            sources.append(Source("pick", scan, region=available))
            if region is not None:
                outlines[scan] = _preview_outline(region, available)
    reason = "" if marks or sources else ("taken by another face" if regions else "not found in any scan")
    return AcquiredFace((*marks, *sources), reason, stickers, names), outlines


def find_faces(root, *, cancelled, progress, found=None, solution=None, reuse=False):
    """Acquire all faces in the active adjustment and save one complete result."""
    root = Path(root).resolve()
    with project_reader(root), capture_reads(include_missing=True) as records:
        inputs = _read_inputs(root, records)
        if solution is not None and solution != inputs.solution:
            raise InvalidMeasurement("The adjustment changed before acquiring faces.")
        if reuse:
            versions = {face.id: json_digest(inputs.acquisition.for_face(face)) for _, face in inputs.objects.faces()}
            existing = load_face_acquisition(root, inputs.solution, listing=True, versions=versions)
            if existing is not None and existing.faces.keys() == versions.keys() and not any(
                    face.stale for face in existing.faces.values()):
                return existing
    links, notices = mark_links(inputs.objects, inputs.marks)
    claims = FacePointClaims()
    pairs = inputs.objects.faces()
    for _, face in pairs:
        sources = (*face.sources, *map(_mark_source, links[face.id]))
        _claim_sources(claims, face.id, sources, inputs.mark_indices)
    crops = surface_crops(cancelled)
    results = {}
    progress(0, len(pairs))
    for index, (_, face) in enumerate(pairs, 1):
        if cancelled():
            return None
        try:
            result, outlines = _find_one(root, inputs, face, links[face.id], claims, crops, cancelled, found is not None)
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
    acquisition = FaceAcquisition(inputs.solution, results, notices)
    with project_writer(root):
        if cancelled():
            return None
        SurveyReadSet(root, records).require_current()
        save_face_acquisition(root, acquisition)
    return acquisition
