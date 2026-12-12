"""Read and assign the placed outlines of saved Mark planes."""

from dataclasses import dataclass, replace

import numpy as np

from cloudet.core.plane_geometry import Plane
from cloudet.core.plane_outline import outline
from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.core.se3 import transform_rows
from cloudet.data.files import capture_reads, content_digest, project_writer
from cloudet.data.object_storage import load_objects, save_objects
from cloudet.data.records import edit_timestamp
from cloudet.register.assign import MarkPlane, assign_mark_planes
from cloudet.register.object_edits import save_mark_assignments
from cloudet.register.object_inputs_view import register_planes


MAX_OUTLINE_SAMPLES = 2048  # Retain the extent without adding a second display cloud.


@dataclass(frozen=True, eq=False)
class MarkGuide:
    """The displayed outline and version of a stored Mark plane."""

    scan: str
    plane_id: int
    title: str
    fingerprint: str
    outline: np.ndarray
    plane: Plane

    @property
    def key(self):
        """Identify the Mark plane independently of its displayed name."""
        return self.scan, self.plane_id


def read_mark_guides(root, transforms, *, surfaces=None):
    """Read the footprints of saved, placed Mark planes."""
    if surfaces is None:
        with capture_reads() as reads:
            records = tuple(register_planes(root, plane_ids=dict.fromkeys(transforms)))
        versioned = ((scan, record, record.doc["name"], content_digest(reads[record.source.resolve()]))
                     for scan, record in records)
    else:
        versioned = ((surface.mark.scan, surface.files, surface.mark.plane, surface.mark.fingerprint)
                     for surface in surfaces if surface.mark.scan in transforms)
    return tuple(guide for scan, record, name, plane_version in versioned
                 if (guide := _placed_guide(scan, record, name, plane_version, transforms[scan])) is not None)


def _placed_guide(scan, record, name, plane_version, transform):
    fit = (record.doc.get("fit") or {}).get("plane")
    if record.ply is None or record.indices is None or not fit:
        return None
    count = len(np.load(record.indices, allow_pickle=False, mmap_mode="r"))
    if not count:
        return None
    rows = np.linspace(0, count - 1, min(count, MAX_OUTLINE_SAMPLES), dtype=np.int64)
    local = read_ply_xyz_rows(record.ply, rows)
    contour = transform_rows(transform, outline(local))
    local_plane = Plane(fit["normal"], fit["d"])
    normal = transform[:3, :3] @ local_plane.normal
    placed = Plane(normal, local_plane.d - normal @ transform[:3, 3])
    return MarkGuide(scan, record.plane_id, name, plane_version, contour, placed)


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

    def save(self, root, expected_version):
        """Apply this confirmed choice when the plane's saved record still matches."""
        with project_writer(root), capture_reads() as reads:
            objects = load_objects(root, expected_version=expected_version)
            _require_current_guide(root, self.guide, reads)
            if self.assign:
                mark = MarkPlane(self.guide.scan, self.guide.plane_id, self.guide.title, fingerprint=self.guide.fingerprint)
                previous = assign_mark_planes(objects, [mark]).given
                return save_mark_assignments(root, [mark], previous, {mark.key: self.face})
            return _remove_guide(root, objects, self.face, self.guide.key)


def _remove_guide(root, objects, face_id, key):
    face = objects.face(face_id)
    face.sources = [source for source in face.sources if source.mark_key != key]
    excluded = tuple(dict.fromkeys((*face.decisions.excluded_marks, key)))
    face.decisions = replace(face.decisions, excluded_marks=excluded, approved=None)
    objects.edits.append({"at": edit_timestamp(), "op": "remove Mark plane", "target": list(key),
                          "before": face_id, "after": None})
    save_objects(root, objects)
    return objects


def _require_current_guide(root, guide, reads):
    records = tuple(register_planes(root, plane_ids={guide.scan: {guide.plane_id}}))
    if len(records) != 1 or content_digest(reads[records[0][1].source.resolve()]) != guide.fingerprint:
        raise ValueError("The Mark plane has changed. Select its current outline.")
