"""Find the scan parts of named faces without editing their manual sources."""

from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np

from cloudet.data.face_acquisition import (
    AcquiredFace, FaceAcquisition, FaceCandidates, adopt_cached_face_acquisition, load_face_acquisition, load_face_candidates,
)
from cloudet.data.files import capture_reads, json_digest, project_reader, project_writer
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans
from cloudet.data.settings import load_settings
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.core.array_backend import COMPUTE_BACKENDS, resolve_compute_backend
from cloudet.core.calculation_errors import SurfaceExtractionRefused
from cloudet.core.plane_outline import outline
from cloudet.core.plane_pick_candidates import PickParams
from cloudet.data.mark_assignment import mark_links
from cloudet.surfaces.mark_guides import MAX_OUTLINE_SAMPLES
from cloudet.data.survey.point_claims import FacePointClaims
from cloudet.data.operations.find_history import (
    automatic_find_block, FIND_CALCULATION_VERSION, derived_find_selection, edited_find_scope, find_action_at,
)
from cloudet.measure.find_recording import FindCalculation
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.data.survey.point_inputs import find_point_receipt
from cloudet.core.block_plane_fit import MIN_SURFACE_POINTS
from cloudet.measure.photogrammetry_seed import photogrammetry_seed
from cloudet.measure.pick_surface import surface_crops
from cloudet.surfaces.coarse_face_search import CoarseFaceSearch
from cloudet.measure.survey_reads import SurveyReadSet
from cloudet.measure.survey_solution import identify_adjustment, resolve_survey_solution


@dataclass(frozen=True)
class _Inputs:
    objects: object
    solution: str
    transforms: dict
    settings: object
    acquisition: AcquisitionInputs
    scan_paths: dict[str, Path]



def _read_inputs(root, *, objects=None, settings=None, suffix=""):
    if objects is None:
        objects = load_objects(root)
    if objects is None or not objects.faces():
        raise InvalidMeasurement("Create objects and faces in Register first.")
    scans = load_scans(root)
    snapshot = read_project_pose_snapshot(root, suffix, scans=scans)
    solution = identify_adjustment(root, suffix, snapshot.registration).identity
    if settings is None:
        settings = load_settings(root)
    acquisition = AcquisitionInputs.read(root, snapshot, objects, settings, scans=scans)
    transforms = snapshot.pose.transforms
    placed = acquisition.scans.cloud_paths
    return _Inputs(objects, solution, transforms, settings, acquisition, placed)


def _mark_source(mark):
    return Source("mark", mark.scan, plane_id=mark.plane_id, plane=mark.plane, fingerprint=mark.fingerprint)


def _find_points(inputs, seed, get_search, excluded_scans, cancelled, preview):
    rules = inputs.settings.rules
    collected, refusals, references = {}, {}, []
    pending = [scan for scan in inputs.scan_paths if scan not in excluded_scans]
    band_mm, angle_mrad = rules.pick_same_face_mm, rules.pick_angle_mrad
    while pending and not cancelled():
        missed = []
        footprints = tuple(references)
        for scan in pending:
            if cancelled():
                break
            try:
                result = get_search().refine_surface(scan, seed, band_mm, angle_mrad, footprints)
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
            result = get_search().refine_local_photo(scan, seed, band_mm, angle_mrad)
        except SurfaceExtractionRefused as error:
            refusals[scan] = str(error)
            continue
        if result is not None:
            collected[scan] = (result[1].index, result if preview else None)
    reasons = [f"{scan}: {error}" for scan, error in refusals.items()]
    return {scan: collected[scan] for scan in inputs.scan_paths if scan in collected}, reasons


def _preview_outline(region, available):
    grown, scan_part = region
    retained = np.flatnonzero(np.isin(scan_part.index, available))
    samples = np.linspace(0, len(retained) - 1, min(len(retained), MAX_OUTLINE_SAMPLES), dtype=np.int64)
    return outline(grown.to_world(*scan_part.uvh[retained[samples]].T))


@dataclass(frozen=True)
class _FaceSearch:
    marks: tuple
    key: str
    placed_photos: tuple
    sticker_names: tuple
    blocked_scans: frozenset


def _face_search(inputs, face, links, cloud_key, compute_backend):
    marks = tuple(_mark_source(link) for link in links)
    names = tuple(name for name in face.photo if name in inputs.acquisition.photos and name not in face.excluded_photo)
    stickers = tuple(sorted({name for mark in links for name in mark.photo if name in face.photo}))
    blocked = frozenset(source.scan for source in (*face.sources, *marks) if source.kind == "mark")
    search_settings = {"face_inputs": inputs.acquisition.for_face(face), "photo_order": names,
                       "scan_inputs": cloud_key, "blocked": sorted(blocked), "version": FIND_CALCULATION_VERSION}
    if compute_backend != "auto":
        search_settings["compute_backend"] = compute_backend
    key = json_digest(search_settings)
    return _FaceSearch(marks, key, names, stickers, blocked)


def _extract_candidates(inputs, intent, get_search, cancelled, preview):
    try:
        seed = photogrammetry_seed([inputs.acquisition.photos[name] for name in intent.placed_photos])
    except InvalidMeasurement as error:
        return FaceCandidates(intent.key, reason=str(error)), {}
    regions, refusals = _find_points(inputs, seed, get_search, intent.blocked_scans, cancelled, preview)
    sources = tuple(Source("pick", scan, region=rows) for scan, (rows, _) in regions.items())
    detail = {scan: region for scan, (_, region) in regions.items() if region is not None}
    return FaceCandidates(intent.key, sources, next(iter(refusals), "not found in any scan")), detail


def _assign_candidates(face, intent, candidates, details, claims):
    sources, outlines = [], {}
    limited = any(source.kind == "mark" for source in face.sources)
    for candidate in candidates.sources:
        scan, rows = candidate.scan, candidate.region
        available = claims.available(face.id, scan, rows)
        limited |= len(available) < len(rows)
        if len(available) >= MIN_SURFACE_POINTS:
            sources.append(Source("pick", scan, region=available))
            if scan in details:
                outlines[scan] = _preview_outline(details[scan], available)
    reason = ""
    if not (intent.marks or sources):
        reason = "taken by another face" if candidates.sources else candidates.reason
    return AcquiredFace((*intent.marks, *sources), reason, intent.sticker_names, intent.placed_photos,
                        limited_by_assignments=limited, candidates=candidates), outlines


@dataclass(frozen=True)
class _SearchPlan:
    inputs: _Inputs
    links: dict
    notices: tuple
    pairs: tuple
    intents: dict
    mark_indices: dict
    compute_backend: str


def _plan_search(inputs, cloud_key, pairs, compute_backend):
    links, notices = mark_links(inputs.objects, (surface.mark for surface in inputs.acquisition.surfaces.values()))
    mark_keys = {source.mark_key for _, face in inputs.objects.faces() for source in face.sources
                 if source.mark_key is not None and source.region is None and source.scan in inputs.scan_paths}
    mark_keys.update(mark.key for group in links.values() for mark in group)
    claims = inputs.acquisition.mark_claims(mark_keys)
    if claims.unreadable:
        (scan, plane), reason = next(iter(claims.unreadable.items()))
        raise InvalidMeasurement(f"Cannot Find while scan {scan}, Mark plane {plane} holds unreadable points: {reason}.")
    intents = {face.id: _face_search(inputs, face, links[face.id], cloud_key, compute_backend) for _, face in pairs}
    return _SearchPlan(inputs, links, notices, tuple(pairs), intents, claims.rows, compute_backend)


def _calculate_regions(root, plan, previous, cancelled, progress, found):
    inputs = plan.inputs
    pairs, intents = plan.pairs, plan.intents
    claims = FacePointClaims()
    for _, face in inputs.objects.faces():
        sources = (*face.sources, *(_mark_source(link) for link in plan.links[face.id]))
        claims.add_sources(face.id, sources, plan.mark_indices)
    crops = surface_crops(cancelled)
    results = {}
    progress(0, len(pairs))

    @cache
    def search():
        detection = inputs.settings.detection
        if plan.compute_backend != "auto":
            detection = detection.on_device(resolve_compute_backend(plan.compute_backend))
        return CoarseFaceSearch(root, inputs.scan_paths, inputs.transforms, detection, crops)

    for index, (_, face) in enumerate(pairs, 1):
        if cancelled():
            return None
        try:
            intent = intents[face.id]
            candidates, details = (previous[face.id], {}) if face.id in previous else _extract_candidates(
                inputs, intent, search, cancelled, found is not None)
            result, outlines = _assign_candidates(face, intent, candidates, details, claims)
            result = replace(result, inputs=inputs.acquisition.for_face(face))
        except InterruptedError:
            if cancelled():
                return None
            raise
        results[face.id] = result
        claims.add_sources(face.id, result.sources, plan.mark_indices)
        if found is not None and not cancelled():
            found(face.id, result, outlines)
        progress(index, len(pairs))
    return results


def _acquisition_record(recording, results, notices):
    versions = recording.versions
    return FaceAcquisition(recording.solution, results, notices, versions.ownership, recording.key,
                           scan_input_version=versions.scan_inputs, mark_claims=versions.mark_claims,
                           derived_find_version=recording.values.get("derived_find_version"))


def _require_compute_backend(backend):
    if not isinstance(backend, str) or backend not in COMPUTE_BACKENDS:
        raise InvalidMeasurement(f"Unknown Find compute backend {backend!r}.")
    return backend


def _operation_compute_backend(action):
    backend = "auto" if action is None else action.values["detection"].get("compute_backend", "auto")
    return _require_compute_backend(backend)


def _find_scope(root, inputs, reuse, compute_backend):
    if not reuse:
        return None, None, "", compute_backend
    history = read_operation_history(root)
    saved = load_face_acquisition(root, inputs.solution, listing=True)
    block = "" if saved is None else automatic_find_block(history, inputs.solution, saved.result_key)
    derived = derived_find_selection(history, inputs.solution,
                                     previously_derived=saved is not None and saved.derived_find_version is not None)
    scope = derived.targets if derived is not None else edited_find_scope(history, inputs.solution)
    action = find_action_at(history, inputs.solution) if history is not None else None
    return scope, derived, block, _operation_compute_backend(action)


def _scoped_pairs(objects, scope):
    pairs = objects.faces()
    if scope is None:
        return pairs
    by_id = {face.id: (owner, face) for owner, face in pairs}
    return [by_id[identity] for identity in scope if identity in by_id]


def find_faces(root, *, cancelled, progress, found=None, solution=None, reuse=False, compute_backend="auto"):
    """Acquire faces, using the recorded device on reuse or the current explicit request otherwise."""
    root = Path(root).resolve()
    if cancelled():
        return None
    compute_backend = _require_compute_backend(compute_backend)
    with project_reader(root), capture_reads(include_missing=True) as records:
        inputs = _read_inputs(root)
        if solution is not None and solution != inputs.solution:
            raise InvalidMeasurement("The adjustment changed before acquiring faces.")
        scope, derived, block, compute_backend = _find_scope(root, inputs, reuse, compute_backend)
        if block:
            return None
        if scope == () and derived is None:
            return load_face_acquisition(root, inputs.solution, listing=True)
        if derived is not None and derived.prior_result_key is not None:
            previous = load_face_acquisition(root, inputs.solution, listing=True)
            if previous is not None and previous.result_key == derived.prior_result_key:
                return previous
        pairs = _scoped_pairs(inputs.objects, scope)
        scans = inputs.acquisition.scans
        try:
            cloud_key = scans.cloud_content_version(root, cancelled=cancelled, remember=True)
        except InterruptedError:
            if cancelled():
                return None
            raise
        versions = inputs.acquisition.acquisition_versions(inputs.objects, cloud_key, pairs=pairs)
        plan = _plan_search(inputs, cloud_key, pairs, compute_backend)
        recording = FindCalculation.capture_discovery(
            inputs.solution, inputs.acquisition, versions,
            compute_backend=plan.compute_backend, derived_version=None if derived is None else derived.version,
        )
        retained = None
        if reuse:
            existing = recording.reusable(root)
            if existing is not None:
                scans.verify_cloud_versions()
                return existing
            retained = recording.reusable(root, retained=True)
        previous = {}
        if reuse and retained is None:
            previous = load_face_candidates(root, inputs.solution, {identity: item.key for identity, item in plan.intents.items()})
    if retained is not None:
        with project_writer(root):
            if cancelled():
                return None
            SurveyReadSet(root, records).require_current()
            scans.verify_cloud_versions()
            adopt_cached_face_acquisition(root, inputs.solution, recording.key)
        return retained
    results = _calculate_regions(root, plan, previous, cancelled, progress, found)
    if results is None:
        return None
    acquisition = _acquisition_record(recording, results, plan.notices)
    with project_writer(root):
        if cancelled():
            return None
        SurveyReadSet(root, records).require_current()
        scans.verify_cloud_versions()
        recording.publish_acquisition(root, acquisition, explicit=not reuse)
    return acquisition


@dataclass(frozen=True)
class FindRevision:
    """A recomputed historical search whose files have yet to be published."""

    operation: object
    acquisition: FaceAcquisition
    reads: SurveyReadSet
    scans: object

    def require_find_inputs(self):
        """Refuse publication if any input changed during the calculation."""
        self.reads.require_current()
        self.scans.verify_cloud_versions()


def _recorded_find_settings(root, action):
    settings = load_settings(root)
    distance, angle, circle_distance, circle_angle = action.values["limits"]
    rules = replace(settings.rules, pick_same_face_mm=distance, pick_angle_mrad=angle,
                    circle_plane_mm=circle_distance, circle_plane_deg=circle_angle)
    geometry = {**action.values["detection"], "compute_backend": settings.detection.compute_backend}
    return replace(settings, rules=rules, detection=PickParams(**geometry))


def _find_input_evidence(acquisition):
    photos, marks = {}, {}
    for face in acquisition.faces.values():
        photos.update(face.inputs.get("photo_points", {}))
        marks.update(((scan, plane), version) for scan, plane, version in face.inputs.get("mark_surfaces", ()))
    return photos, marks


def _require_find_evidence(root, action, inputs, pairs, recording, evidence_key, point_receipt):
    scans = inputs.acquisition.scans
    if (recording.versions.scan_inputs != point_receipt["scan_input_version"] or
            [source.scan for source in scans.sources] != point_receipt["placed_scans"]):
        raise InvalidMeasurement("The source clouds changed since this Find was recorded.")
    saved = load_face_acquisition(root, inputs.solution, listing=True, result_key=evidence_key)
    if saved is None:
        raise InvalidMeasurement("The original Find result and its input evidence are missing.")
    if saved.mark_claims != recording.versions.mark_claims:
        raise InvalidMeasurement("The original Mark vertices could not be verified. Run Find again.")
    photos, marks = _find_input_evidence(saved)
    for _, face in pairs:
        values = inputs.acquisition.for_face(face)
        if any(name not in photos or photos[name] != xyz for name, xyz in values["photo_points"].items()):
            raise InvalidMeasurement(f"{face.name}: the recorded photogrammetry is unavailable.")
    for _, face in inputs.objects.faces():
        values = inputs.acquisition.for_face(face)
        if any((scan, plane) not in marks or marks[scan, plane] != version
               for scan, plane, version in values.get("mark_surfaces", ())):
            raise InvalidMeasurement(f"{face.name}: a recorded Mark plane that held scan points has changed.")
    if (saved.mark_claims or marks) and action.values["assignments"] != recording.values["assignments"]:
        raise InvalidMeasurement("The original Mark vertices could not be verified. Run Find again.")


def _find_revision_inputs(root, action, objects, identities, records, options):
    compute_backend = _operation_compute_backend(action)
    evidence_key, cancelled = options
    point_receipt = find_point_receipt(action.values)
    selection = resolve_survey_solution(root, action.values["adjustment"])
    if selection.suffix is None:
        raise InvalidMeasurement("The adjustment used by this Find is no longer saved.")
    settings = _recorded_find_settings(root, action)
    inputs = _read_inputs(root, objects=objects, settings=settings, suffix=selection.suffix)
    if inputs.solution != selection.identity:
        raise InvalidMeasurement("The saved adjustment changed since this Find was recorded.")
    selected = tuple(dict.fromkeys(identities))
    pairs = _scoped_pairs(objects, selected)
    if not pairs or len(pairs) != len(selected):
        raise InvalidMeasurement("Choose faces that were available when this Find was run.")
    scans = inputs.acquisition.scans
    key = scans.cloud_content_version(root, cancelled=cancelled, remember=True)
    versions = inputs.acquisition.acquisition_versions(objects, key, pairs=pairs)
    recording = FindCalculation.capture_discovery(inputs.solution, inputs.acquisition, versions,
                                                  compute_backend=compute_backend, creates=action.creates)
    _require_find_evidence(root, action, inputs, pairs, recording, evidence_key, point_receipt)
    return _plan_search(inputs, key, pairs, compute_backend), recording


def revise_find(root, action, objects, identities, *, evidence_key, cancelled):
    """Calculate replacement Find targets in the original adjustment and settings."""
    with project_reader(root), capture_reads(include_missing=True) as records:
        plan, recording = _find_revision_inputs(root, action, objects, identities, records, (evidence_key, cancelled))
        keys = {identity: item.key for identity, item in plan.intents.items()}
        previous = load_face_candidates(root, recording.solution, keys, result_key=evidence_key)
    results = _calculate_regions(root, plan, previous, cancelled, lambda _done, _total: None, None)
    if results is None:
        return None
    acquisition = _acquisition_record(recording, results, plan.notices)
    operation = recording.as_find_operation(prior=action)
    return FindRevision(operation, acquisition, SurveyReadSet(root, records), plan.inputs.acquisition.scans)
