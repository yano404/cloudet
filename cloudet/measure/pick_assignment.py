"""Assign the measured region of one Pick and save its scan sources."""

from dataclasses import dataclass

import numpy as np

from cloudet.core.se3 import transform_rows
from cloudet.data.files import FileVersion, capture_reads, project_writer
from cloudet.data.markers import load_markers
from cloudet.data.objects import Objects
from cloudet.data.object_faces import Source
from cloudet.data.object_storage import ANY_OBJECTS_VERSION, load_objects, objects_version, save_objects
from cloudet.data.operations.catalogue_picks import record_measured_pick
from cloudet.data.photo_matches import current_matches, load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.scans import load_scans, resolve_cloud_path
from cloudet.data.settings import load_settings
from cloudet.measure.adjusted_photogrammetry import resolve_adjusted_photogrammetry
from cloudet.measure.constants import MIN_PICK_POINTS
from cloudet.measure.face_source_points import read_source_points
from cloudet.measure.measure_records import load_active_survey
from cloudet.data.survey.measurement_errors import InvalidMeasurement
from cloudet.measure.pick_routing import PickInfo, Routing, add_pick, face_geom, route_pick
from cloudet.measure.survey_solution import identify_adjustment
from cloudet.data.mark_planes.catalogue import register_planes
from cloudet.data.mark_planes.reader import UnreadablePlaneInliers, read_plane_inlier_region


SHARED_REGION_FRACTION = 0.5  # Original rows shared with the smaller of two matching regions.


@dataclass(frozen=True)
class PickEdit:
    """The sources before one manual Pick and the version it wrote."""

    sources: tuple[Source, ...]
    version: FileVersion


@dataclass(frozen=True)
class PickAssignment:
    """A saved destination and the number of new original rows per scan."""

    objects: Objects
    face_id: str | None
    reason: str
    counts: dict
    notices: tuple[str, ...] = ()
    edit: PickEdit | None = None


def _parts(face):
    return {face.scan: face.index, **{scan: region.index for scan, region in face.regions.items()}}


def _shared_region_rows(selected, recorded):
    common = len(np.intersect1d(selected, recorded))
    return common if common >= MIN_PICK_POINTS and common >= SHARED_REGION_FRACTION * min(len(selected), len(recorded)) else 0


def _covered_mark(project, parts):
    try:
        candidates = tuple(register_planes(project, plane_ids=dict.fromkeys(parts), require_inliers=True))
    except UnreadablePlaneInliers as error:
        raise InvalidMeasurement(str(error)) from error
    for scan, saved in candidates:
        name = f"{scan} › {saved.doc.get('name', f'p{saved.plane_id}')}"
        try:
            region = read_plane_inlier_region(saved)
        except (OSError, ValueError, IndexError, EOFError) as error:
            raise InvalidMeasurement(f"{name}: {error}") from error
        if region is not None:
            indices, mask = region
            if _shared_region_rows(parts[scan], indices[mask]):
                return name
    return None



def _matching_pick_faces(objects, parts):
    matching = {}
    for _, face in objects.faces():
        scans = {source.scan for source in face.sources
                 if source.kind == "pick" and source.scan in parts and source.region is not None
                 and _shared_region_rows(parts[source.scan], source.region)}
        if scans:
            matching[face.id] = tuple(sorted(scans))
    return matching


def _sticker_names(project, face, poses, scans, tolerance):
    markers = load_markers(project)
    matches = current_matches(load_matches(project), load_photogrammetry(project), markers)
    if markers is None or matches is None:
        return ()
    names = {pair.marker: pair.photo for pair in matches.used_pairs()}
    bins = set(zip(face.bins_i, face.bins_j))
    found = set()
    for observation in markers:
        scan = observation.scan
        if (observation.kind != "sticker" or not observation.use or observation.marker not in names
                or scan not in scans):
            continue
        point = transform_rows(poses[scan], np.asarray(observation.xyz).reshape(1, 3))[0] - face.origin
        if abs(point @ face.n) <= tolerance:
            cell = tuple(np.floor(np.array([point @ face.u, point @ face.v]) / face.bin_mm).astype(int))
            if cell in bins:
                found.add(names[observation.marker])
    return tuple(sorted(found))


def _photo_coordinates(project, snapshot):
    adjusted = resolve_adjusted_photogrammetry(project, snapshot)
    return {} if adjusted is None else adjusted.coordinates()


def _existing_geometries(project, objects, snapshot, pick, rules, records):
    registered = snapshot.pose.transforms
    scans = load_scans(project)
    clouds = {scan.id: resolve_cloud_path(project, scan) for scan in scans.enabled()}
    photo = _photo_coordinates(project, snapshot)
    saved = load_active_survey(project)
    position = np.mean(pick.points, axis=0)
    for _, face in objects.faces():
        fit = None if saved is None or not saved.is_current else saved.face(face.id)
        plane = None if fit is None else fit.plane
        if plane is not None and abs(position @ plane.normal + plane.d) > rules.pick_same_face_mm:
            continue
        points = [np.asarray([photo[name] for name in face.photo if name in photo and name not in face.excluded_photo])]
        for source in face.sources:
            if source.scan not in registered:
                continue
            try:
                local = read_source_points(project, source, clouds, records)
            except (OSError, ValueError):
                continue
            points.append(transform_rows(registered[source.scan], local))
        samples = [part for part in points if len(part)]
        if samples:
            geometry = face_geom(face.id, np.concatenate(samples), None if plane is None else plane.normal)
            if geometry is not None:
                yield face.id, geometry


def save_pick(project, picked, *, destination=None, expected_version=ANY_OBJECTS_VERSION, replace_pick=None):
    """Route once across all supporting scans and merge only new source indices."""
    with project_writer(project), capture_reads() as reads:
        snapshot = read_project_pose_snapshot(project)
        if identify_adjustment(project, "", snapshot.registration) != picked.solution:
            raise InvalidMeasurement("The adjustment changed. Pick again in the current solution.")
        version = replace_pick.version if replace_pick is not None else expected_version
        objects = load_objects(project, expected_version=version) or Objects()
        before = ()
        original = None
        if destination is not None:
            chosen = objects.face(destination)
            original = tuple(chosen.sources)
            if replace_pick is not None:
                chosen.sources = list(replace_pick.sources)
            before = tuple(chosen.sources)
        face = picked.face
        parts = _parts(face)
        if destination is None and (mark := _covered_mark(project, parts)):
            return PickAssignment(objects, None, f"Already marked on {mark}. Click its outline in Measure to assign it.", {})
        rules = load_settings(project).rules
        names = _sticker_names(project, face, snapshot.pose.transforms, parts, rules.circle_plane_mm)
        points = np.vstack([face.uvh, *(region.uvh for region in face.regions.values())])
        world = face.to_world(*points.T)
        pick = PickInfo(face.scan, face.index, names, face.n, world)
        geometries = _existing_geometries(project, objects, snapshot, pick, rules, reads)
        shared_faces = _matching_pick_faces(objects, parts)
        route = route_pick(objects, pick, geometries, add_to=destination, values=rules, shared_faces=shared_faces)
        if route.rule == "refused":
            return PickAssignment(objects, None, route.why, {})
        created = route.face is None
        if original is None:
            original = () if created else tuple(objects.face(route.face).sources)
        counts = {}
        for scan, indices in parts.items():
            target, counts[scan] = add_pick(objects, route, PickInfo(scan, indices))
            route = Routing(target.id, route.rule, route.why, route.notices)
        edit = None
        if any(counts.values()) or replace_pick is not None:
            if picked.point_files is not None:
                picked.point_files.verify_cloud_versions("Pick")
            operation, regions = record_measured_pick(target, original, counts, picked.compute_backend, created=created,
                                                       replacing=replace_pick is not None)
            save_objects(project, objects, action=operation, additional_regions=regions)
            if destination is not None:
                edit = PickEdit(before, objects_version(project))
        return PickAssignment(objects, route.face, route.why, counts, tuple(route.notices), edit)
