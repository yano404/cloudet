"""Track the assigned photos and sticker links that can change automatic faces."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import cached_property

import numpy as np

from cloudet.data.face_acquisition import AcquiredFace, read_acquisition_index
from cloudet.data.markers import load_markers
from cloudet.data.files import capture_reads, content_digest, json_digest
from cloudet.data.mark_planes.reader import read_vertex_attachment
from cloudet.data.object_face_records import source_to_record
from cloudet.data.operations.find_history import automatic_find_block, FIND_SELECTION_CHANGED, derived_find_selection
from cloudet.data.operations.operation_history import read_operation_history
from cloudet.measure.adjusted_photogrammetry import resolve_adjusted_photogrammetry
from cloudet.data.photo_matches import current_matches, load_matches
from cloudet.data.photogrammetry import load_photogrammetry
from cloudet.data.settings import CloudetSettings, load_settings
from cloudet.data.scans import load_scans
from cloudet.measure.acquisition_scans import AcquisitionScans
from cloudet.data.registration_files import photogrammetry_placement
from cloudet.surfaces.mark_surfaces import MarkSurface, read_mark_surfaces


def placed_photo_points(root, snapshot):
    """Read enabled photo points in the saved adjustment's coordinate frame."""
    adjusted = resolve_adjusted_photogrammetry(root, snapshot)
    return {} if adjusted is None else {name: point.placed_xyz for name, point in adjusted.points.items()
                                        if point.observation.use}


def acquisition_photo_points(photos, registration):
    """Place the enabled photo observations in the adjustment's axes."""
    placement = photogrammetry_placement(registration)
    if photos is None or placement is None:
        return {}
    linear, offset = placement
    return {point.name: linear @ np.asarray(point.xyz, dtype=np.float64) + offset
            for point in photos.points if point.use}


def plane_pair_observations(objects, markers, matches):
    """Identify the saved sticker and photo observations associated with each plane."""
    owners = {name: face.id for _, face in objects.faces() for name in face.photo if name not in face.excluded_photo}
    photos = {} if matches is None else {pair.marker: pair.photo for pair in matches.used_pairs()}
    by_plane = defaultdict(list)
    for row in markers or ():
        if row.kind == "sticker" and row.plane_id is not None and row.marker in photos:
            photo = photos[row.marker]
            by_plane[(row.scan, row.plane_id)].append((photo, owners.get(photo), row.circle_index, row.marker))
    return dict(by_plane)


@dataclass(frozen=True)
class AcquisitionVersions:
    """The current per-face inputs, point files and competing assignments."""

    faces: dict[str, str]
    ownership: str
    scan_inputs: str
    mark_claims: dict
    unreadable_mark_scans: frozenset[str]


def load_current_acquisition(root, solution, versions, *, listing=False, only=None, result_key=None, index=None):
    """Load only the saved Find regions whose original inputs still match."""
    if index is None:
        index = read_acquisition_index(root, solution, result_key=result_key)
    if index is None:
        return None
    saved = index.acquisition
    with capture_reads(isolated=True):
        history = read_operation_history(root)
    selection_problem = automatic_find_block(history, solution, saved.result_key)
    if not selection_problem and result_key is None and acquisition_find_selection_changed(history, saved):
        selection_problem = FIND_SELECTION_CHANGED
    changed_scans = _changed_mark_scans(saved.mark_claims, versions.mark_claims)
    # A bad attachment on one scan must not invalidate previously found regions on other scans.
    partial = bool(changed_scans) and changed_scans <= versions.unreadable_mark_scans
    faces = {}
    for identity, entry in index.entries.items():
        if only is not None and identity != only:
            continue
        reason = selection_problem or _outdated_face_reason(
            saved, entry, index.candidates.get(identity), identity, versions, changed_scans, partial,
        )
        if not reason:
            faces[identity] = index.load_face(identity, listing=listing)
        elif identity in versions.faces and (listing or entry["sources"]):
            faces[identity] = AcquiredFace(reason=reason, stale=True)
    return replace(saved, faces=faces)


def acquisition_find_selection_changed(history, acquisition):
    """Tell whether a saved acquisition uses a superseded Find selection."""
    selection = derived_find_selection(history, acquisition.solution,
                                       previously_derived=acquisition.derived_find_version is not None)
    if selection is None:
        return acquisition.derived_find_version is not None
    if selection.targets is None and acquisition.derived_find_version is None:
        return False
    return not selection.matches(acquisition.derived_find_version, acquisition.result_key)


def _changed_mark_scans(saved, current):
    return {scan for scan in saved.keys() | current.keys() if saved.get(scan) != current.get(scan)}


def _outdated_face_reason(saved, entry, candidates, identity, versions, changed_scans, partial):
    if saved.scan_input_version != versions.scan_inputs:
        return ("source cloud versions were not recorded" if saved.scan_input_version is None else
                "source clouds could not be verified against this Find")
    sources = (*entry["sources"], *(candidates or {}).get("sources", ()))
    if not partial and any(source["scan"] in changed_scans for source in sources):
        return "Mark plane assignments changed since Find"
    inputs = entry.get("inputs")
    if not isinstance(inputs, dict) or versions.faces.get(identity) != json_digest(inputs):
        return "inputs changed since Find"
    if not partial and entry.get("limited_by_assignments") and saved.ownership_version != versions.ownership:
        return "assignments changed since Find"
    return ""


@dataclass(frozen=True)
class MarkClaims:
    """Vertex rows of the Mark assignments and sources that cannot be read."""

    rows: dict
    unreadable: dict

    @property
    def blocked_scans(self):
        """Scans whose automatic regions cannot respect the Mark assignments."""
        return {scan for scan, _ in self.unreadable}


@dataclass(frozen=True)
class AcquisitionInputs:
    """Inputs whose values determine automatically claimed points or Mark planes."""

    photos: dict
    paired_planes: dict
    settings: CloudetSettings
    surfaces: dict[tuple[str, int], MarkSurface]
    scans: AcquisitionScans

    @classmethod
    def read(cls, root, snapshot, objects, settings=None, *, scans=None):
        """Capture only the settings, photos and pairings used by automatic discovery."""
        if settings is None:
            settings = load_settings(root)
        markers = load_markers(root)
        matches = current_matches(load_matches(root), load_photogrammetry(root), markers)
        by_plane = plane_pair_observations(objects, markers, matches)
        used_planes = {key for key, rows in by_plane.items() if any(row[1] is not None for row in rows)}
        used_planes.update(source.mark_key for _, face in objects.faces()
                           for source in face.sources if source.mark_key is not None)
        placed = snapshot.pose.transforms
        plane_ids = defaultdict(set)
        for scan, plane in used_planes:
            if scan in placed:
                plane_ids[scan].add(plane)
        scans = load_scans(root) if scans is None else scans
        surfaces = read_mark_surfaces(root, markers, matches, settings.rules, plane_ids=plane_ids, scans=scans)
        point_files = AcquisitionScans.capture_placed_files(root, scans.scans if scans is not None else (), placed)
        return cls(placed_photo_points(root, snapshot), by_plane, settings,
                   {surface.mark.key: surface for surface in surfaces}, point_files)

    def acquisition_versions(self, objects, cloud_version, *, pairs=None, unreadable_mark_scans=()):
        """Identify the acquisition inputs shared by Find, the guide and Measure."""
        selected = objects.faces() if pairs is None else pairs
        faces = {face.id: json_digest(self.for_face(face)) for _, face in selected}
        claims = defaultdict(list)
        for _, face in objects.faces():
            for source in face.sources:
                if source.mark_key is not None:
                    key = source.mark_key
                    claim = self._claim_values(source)
                    claims[source.scan].append((face.id, key, json_digest(claim)))
        versions = {scan: json_digest(sorted(assigned)) for scan, assigned in claims.items()}
        return AcquisitionVersions(faces, self.ownership_version(objects), cloud_version, versions,
                                   frozenset(unreadable_mark_scans))

    @cached_property
    def _saved_claims(self):
        rows, unreadable = {}, {}
        for key, surface in sorted(self.surfaces.items()):
            path = surface.files.inliers.get(("plane", None))
            if path is None:
                unreadable[key] = "the linked plane has no readable vertex attachment"
                continue
            try:
                rows[key] = read_vertex_attachment(path)
            except (OSError, ValueError, IndexError, EOFError) as error:
                unreadable[key] = str(error)
        return MarkClaims(rows, unreadable)

    def mark_claims(self, keys):
        """Retain the unreadable claims instead of treating their points as free."""
        selected = sorted(set(keys))
        if not selected:
            return MarkClaims({}, {})
        saved = self._saved_claims
        rows = {key: saved.rows[key] for key in selected if key in saved.rows}
        unreadable = {key: saved.unreadable.get(key, "the linked plane has no readable vertex attachment")
                      for key in selected if key not in saved.rows}
        return MarkClaims(rows, unreadable)

    @cached_property
    def _mark_vertex_versions(self):
        return {key: content_digest(memoryview(rows.astype("<i8", copy=False)).cast("B"))
                for key, rows in self._saved_claims.rows.items()}

    def search_ownership(self, ownership):
        """Identify the actual vertex attachments used when recording a Find."""
        if not self.surfaces:
            return ownership
        rows = [(scan, plane, version) for (scan, plane), version in sorted(self._mark_vertex_versions.items())]
        return json_digest((ownership, rows))

    def for_face(self, face):
        """Collect the inputs to this face without depending on labels or manual regions."""
        names = sorted(name for name in face.photo if name not in face.excluded_photo)
        points = {name: self.photos[name].tolist() if name in self.photos else None for name in names}
        guides = [
            (scan, plane, sorted((row[0], row[1] or "", -1 if row[2] is None else row[2], row[3]) for row in paired))
            for (scan, plane), paired in sorted(self.paired_planes.items())
            if any(row[1] == face.id for row in paired)
        ]
        rules = self.settings.rules
        limits = (rules.pick_same_face_mm, rules.pick_angle_mrad, rules.circle_plane_mm, rules.circle_plane_deg)
        inputs = {"photo_points": points, "paired_planes": guides, "search_limits": limits,
                  "plane_detection": asdict(self.settings.detection)}
        if guides:
            inputs["mark_surfaces"] = [(scan, plane, self._mark_version((scan, plane))) for scan, plane, _ in guides]
            inputs["mark_vertices"] = [(scan, plane, self._mark_vertex_versions.get((scan, plane)))
                                       for scan, plane, _ in guides]
        return inputs

    def _mark_version(self, key):
        surface = self.surfaces.get(key)
        return None if surface is None else surface.mark.fingerprint

    def ownership_version(self, objects):
        """Identify how the faces claim the original scan vertices."""
        return json_digest([
            (face.id, self.for_face(face), face.photo, sorted(face.decisions.excluded_marks),
             [self._claim_values(source) for source in face.sources])
            for _, face in objects.faces()
        ])

    def _claim_values(self, source):
        record = source_to_record(source)
        values = {key: value for key, value in record.items()
                  if key in ("kind", "scan", "plane_id", "region", "refs")}
        if source.mark_key is not None:
            values["fingerprint"] = self._mark_version(source.mark_key)
            if source.region is None:
                values["inliers"] = self._mark_vertex_versions.get(source.mark_key)
        return values
