"""Small scene guides for the faces available to Measure."""

from dataclasses import dataclass

from cloudet.data.face_acquisition import load_face_acquisition
from cloudet.data.files import capture_reads, json_digest, project_reader
from cloudet.data.object_storage import load_objects
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.objects import Objects
from cloudet.measure.acquisition_inputs import AcquisitionInputs
from cloudet.measure.survey_solution import identify_adjustment
from cloudet.surfaces.mark_guides import MarkGuide, read_mark_guides


@dataclass(frozen=True, eq=False)
class FaceGuides:
    """Placed photo points and the automatic result for the current solution."""

    photos: dict
    marks: tuple[MarkGuide, ...]
    acquired: object


def read_face_guides(root):
    """Read the acquisition and the minimal geometry needed before a face is fitted."""
    with project_reader(root), capture_reads() as reads:
        snapshot = read_project_pose_snapshot(root)
        identity = identify_adjustment(root, "", snapshot.registration, reads).identity
        objects = load_objects(root) or Objects()
        inputs = AcquisitionInputs.read(root, snapshot, objects)
        keys = {face.id: json_digest(inputs.for_face(face)) for _, face in objects.faces()}
        return FaceGuides(inputs.photos, read_mark_guides(root, snapshot.pose.transforms),
                          load_face_acquisition(root, identity, listing=True, versions=keys))
