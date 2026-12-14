"""Read and assign the placed outlines of saved Mark planes."""

from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from cloudet.core.plane_geometry import Plane
from cloudet.core.plane_outline import outline
from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.core.se3 import transform_rows
from cloudet.data.files import capture_reads, content_digest, project_writer
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.operations.catalogue_operations import CatalogueAction
from cloudet.data.records import edit_timestamp
from cloudet.surfaces.face_links import FaceLinks
from cloudet.data.mark_planes.catalogue import SavedMarkPlane, register_planes
from cloudet.data.mark_planes.reader import PlaneFileVersion


MAX_OUTLINE_SAMPLES = 2048  # Retain the extent without adding a second display cloud.


@dataclass(frozen=True, eq=False)
class MarkGuide:
    """The displayed outline and version of a stored Mark plane."""

    scan: str
    plane_id: int
    title: str
    fingerprint: str
    files_version: PlaneFileVersion
    outline: np.ndarray
    plane: Plane

    @property
    def key(self):
        """Identify the Mark plane independently of its displayed name."""
        return self.scan, self.plane_id


class MarkGuideCache:
    """Remember each saved plane's scan-local outline independently of its placement."""

    def __init__(self):
        self._outlines = {}
        self._reading = Lock()

    def place_guides(self, planes, transforms, *, cancelled=None):
        """Read a changed outline only when its scan is requested for display."""
        guides = []
        for saved in planes:
            if cancelled is not None and cancelled():
                break
            transform = transforms.get(saved.scan)
            if transform is None:
                continue
            record = saved.record
            key = saved.scan, record.plane_id
            with self._reading:
                contour = self._outline_for(key, record)
            if contour is not None:
                guides.append(_placed_guide(saved, contour, transform))
        return tuple(guides)

    def _outline_for(self, key, record):
        if not record.outline_files_match():
            return None
        cached = self._outlines.get(key)
        if cached is not None and cached[0] == record.version:
            return cached[1]
        try:
            contour = _local_mark_outline(record)
        except (EOFError, IndexError, OSError, ValueError):
            if not record.outline_files_match():
                return None
            raise
        if not record.outline_files_match():
            return None
        self._outlines[key] = record.version, contour
        return contour


def read_mark_guides(root, transforms, *, surfaces=None):
    """Read the footprints of saved, placed Mark planes."""
    if surfaces is None:
        with capture_reads() as reads:
            records = tuple(register_planes(root, plane_ids=dict.fromkeys(transforms)))
        planes = (SavedMarkPlane(scan, record, content_digest(reads[record.source.resolve()]))
                  for scan, record in records)
    else:
        planes = (SavedMarkPlane(surface.mark.scan, surface.files, surface.mark.fingerprint)
                  for surface in surfaces)
    return MarkGuideCache().place_guides(planes, transforms)


def _local_mark_outline(record):
    fit = (record.doc.get("fit") or {}).get("plane")
    if record.ply is None or record.indices is None or not fit:
        return None
    count = len(np.load(record.indices, allow_pickle=False, mmap_mode="r"))
    if not count:
        return None
    rows = np.linspace(0, count - 1, min(count, MAX_OUTLINE_SAMPLES), dtype=np.int64)
    return outline(read_ply_xyz_rows(record.ply, rows))


def _placed_guide(saved, contour, transform):
    record = saved.record
    fit = record.doc["fit"]["plane"]
    local_plane = Plane(fit["normal"], fit["d"])
    normal = transform[:3, :3] @ local_plane.normal
    placed = Plane(normal, local_plane.d - normal @ transform[:3, 3])
    title = record.doc.get("name", f"p{record.plane_id}")
    return MarkGuide(saved.scan, record.plane_id, title, saved.fingerprint, record.version,
                     transform_rows(transform, contour), placed)


@dataclass(frozen=True)
class MarkGuideChange:
    """One visible plane to add to or remove from an object face."""

    guide: MarkGuide
    face: str
    assign: bool

    @property
    def label(self):
        """Name the saved edit for both workspaces."""
        return "Mark plane assignment" if self.assign else "Mark plane removal"

    def save(self, root, expected_version, *, notices=None, authored=False):
        """Apply this confirmed choice when the plane's saved record still matches."""
        with project_writer(root), capture_reads() as reads:
            objects = load_objects(root, expected_version=expected_version)
            _require_current_guide(root, self.guide, reads)
            if self.assign:
                FaceLinks.read(root).attach(objects, self.guide.key, self.face, [] if notices is None else notices)
            else:
                _remove_guide(objects, self.face, self.guide.key)
            action = None
            if authored:
                workspace = authored if isinstance(authored, str) else None
                action = CatalogueAction("assign_mark_plane" if self.assign else "remove_mark_plane", workspace=workspace)
            save_objects(root, objects, action=action)
            return objects


def _remove_guide(objects, face_id, key):
    face = objects.face(face_id)
    face.sources = [source for source in face.sources if source.mark_key != key]
    excluded = tuple(dict.fromkeys((*face.decisions.excluded_marks, key)))
    face.decisions = replace(face.decisions, excluded_marks=excluded, approved=None)
    objects.edits.append({"at": edit_timestamp(), "op": "remove Mark plane", "target": list(key),
                          "before": face_id, "after": None})


def _require_current_guide(root, guide, reads):
    records = tuple(register_planes(root, plane_ids={guide.scan: {guide.plane_id}}))
    if len(records) == 1:
        _, current = records[0]
        if current.version == guide.files_version and content_digest(reads[current.source.resolve()]) == guide.fingerprint:
            return
    raise ValueError("The Mark plane has changed. Select its current outline.")
