"""Small scene guides for the faces and Mark planes available to Measure."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

from cloudet.core.plyio import read_ply_xyz_rows
from cloudet.core.se3 import transform_rows
from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.files import capture_reads, content_digest, json_digest, project_reader, project_writer
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.objects import Objects
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.measure.survey_solution import identify_adjustment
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

    @property
    def key(self):
        """Identify the Mark plane independently of its displayed name."""
        return self.scan, self.plane_id


@dataclass(frozen=True, eq=False)
class FaceGuides:
    """Placed photo points and the automatic result for the current solution."""

    photos: dict
    marks: tuple[MarkGuide, ...]
    acquired: object


def outline(points):
    """Project points in their fitted plane and return the ordered extent."""
    if len(points) < 3:
        return points
    centre = points.mean(axis=0)
    _, singular, vectors = np.linalg.svd(points - centre, full_matrices=False)
    axes = vectors[:2]
    if singular[0] == 0:
        return points[:1]
    local = (points - centre) @ axes.T
    if singular[1] <= np.finfo(float).eps * singular[0] * len(points):
        return points[[int(np.argmin(local[:, 0])), int(np.argmax(local[:, 0]))]]
    return centre + local[ConvexHull(local).vertices] @ axes


def _mark_guides(root, transforms, records):
    for scan, record in register_planes(root, plane_ids=dict.fromkeys(transforms)):
        if record.ply is None or record.indices is None or not (record.doc.get("fit") or {}).get("plane"):
            continue
        count = len(np.load(record.indices, allow_pickle=False, mmap_mode="r"))
        if not count:
            continue
        rows = np.linspace(0, count - 1, min(count, MAX_OUTLINE_SAMPLES), dtype=np.int64)
        local = read_ply_xyz_rows(record.ply, rows)
        contour = transform_rows(transforms[scan], outline(local))
        digest = content_digest(records[record.source.resolve()])
        yield MarkGuide(scan, record.plane_id, record.doc["name"], digest, contour)


def read_face_guides(root):
    """Read the acquisition and the minimal geometry needed before a face is fitted."""
    with project_reader(root), capture_reads() as reads:
        snapshot = read_project_pose_snapshot(root)
        identity = identify_adjustment(root, "", snapshot.registration, reads).identity
        objects = load_objects(root) or Objects()
        inputs = AcquisitionInputs.read(root, snapshot, objects)
        keys = {face.id: json_digest(inputs.for_face(face)) for _, face in objects.faces()}
        return FaceGuides(inputs.photos, tuple(_mark_guides(root, snapshot.pose.transforms, reads)),
                          load_face_acquisition(root, identity, listing=True, versions=keys))


def assign_mark_guide(root, face_id, guide, expected_version):
    """Save the Mark plane indicated in the scene if its record still matches."""
    with project_writer(root), capture_reads() as reads:
        objects = load_objects(root, expected_version=expected_version)
        records = tuple(register_planes(root, plane_ids={guide.scan: {guide.plane_id}}))
        if len(records) != 1 or content_digest(reads[records[0][1].source.resolve()]) != guide.fingerprint:
            raise ValueError("The Mark plane has changed. Select its current outline.")
        mark = MarkPlane(guide.scan, guide.plane_id, guide.title, fingerprint=guide.fingerprint)
        previous = assign_mark_planes(objects, [mark]).given
        return save_mark_assignments(root, [mark], previous, {mark.key: face_id})
