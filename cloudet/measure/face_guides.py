"""Small scene guides for the faces available to Measure."""

from dataclasses import dataclass

from cloudet.data.photo_matches import current_matches
from cloudet.data.face_acquisition import face_acquisition_path
from cloudet.data.files import capture_reads, project_reader
from cloudet.data.object_storage import load_object_listing
from cloudet.data.pose_files import read_project_pose_snapshot
from cloudet.data.objects import Objects
from cloudet.measure.acquisition_scans import AcquisitionScans
from cloudet.measure.acquisition_inputs import (
    AcquisitionInputs, acquisition_photo_points, load_current_acquisition, plane_pair_observations,
)
from cloudet.measure.survey_solution import identify_adjustment
from cloudet.surfaces.mark_guides import MarkGuide, MarkGuideCache, read_mark_guides
from cloudet.surfaces.mark_surfaces import surfaces_from_marks


@dataclass(frozen=True, eq=False)
class FaceGuides:
    """Placed photo points and the automatic result for the current solution."""

    photos: dict
    marks: tuple[MarkGuide, ...]
    acquired: object


@dataclass(frozen=True, eq=False)
class DisplayGuideInputs:
    """The shared catalogue and placement needed to show acquired faces."""

    identity: str
    settings: object
    registration: dict | None
    transforms: dict
    catalogue: object
    outlines: MarkGuideCache
    scans: tuple

    def from_open_records(self, root):
        """Resolve guides from the same saved records the window already holds."""
        records = self.catalogue
        objects = records.objects or Objects()
        planes = tuple(plane for plane in records.mark_planes if plane.scan in self.transforms)
        matches = current_matches(records.matches, records.photo, records.markers)
        surfaces = surfaces_from_marks(planes, records.markers, matches, self.settings.rules)
        inputs = AcquisitionInputs(acquisition_photo_points(records.photo, self.registration),
                                   plane_pair_observations(objects, records.markers, matches),
                                   self.settings, {surface.mark.key: surface for surface in surfaces},
                                   AcquisitionScans.capture_placed_files(root, self.scans, self.transforms))
        return objects, inputs


def read_face_guides(root, *, display: DisplayGuideInputs | None = None, cancelled=None):
    """Read the acquisition and provide the geometry to display its source guides."""
    with project_reader(root), capture_reads() as reads:
        if display is None:
            snapshot = read_project_pose_snapshot(root)
            identity = identify_adjustment(root, "", snapshot.registration, reads).identity
            objects = load_object_listing(root) or Objects()
            inputs = AcquisitionInputs.read(root, snapshot, objects)
            outlines = read_mark_guides(root, snapshot.pose.transforms)
        else:
            identity = display.identity
            objects, inputs = display.from_open_records(root)
        acquired = None
        if face_acquisition_path(root, identity).is_file():
            cloud_version = inputs.scans.cloud_content_version(root, cancelled=cancelled)
            versions = inputs.acquisition_versions(objects, cloud_version)
            acquired = load_current_acquisition(root, identity, versions, listing=True)
    if display is not None:
        outlines = display.outlines.place_guides(display.catalogue.mark_planes, display.transforms, cancelled=cancelled)
    return FaceGuides(inputs.photos, outlines, acquired)
