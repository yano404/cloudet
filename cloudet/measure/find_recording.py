"""Identify and preserve the result of a Find operation."""

from dataclasses import asdict, dataclass

from cloudet.data.face_acquisition import (
    AcquisitionVersions, cached_face_acquisition_path, face_acquisition_path, load_face_acquisition,
    save_face_acquisition,
)
from cloudet.data.operations.operation_history import Operation, read_operation_history
from cloudet.data.operations.operation_results import operation_result_key
from cloudet.data.operations.operation_updates import publish_operations, record_operation


FIND_CALCULATION_VERSION = 2


@dataclass(frozen=True)
class FindRecording:
    """One search's explicit choices and the inputs that determine its results."""

    operation: Operation
    versions: AcquisitionVersions
    solution: str
    key: str

    @classmethod
    def capture_discovery(cls, solution, objects, inputs, cloud_key):
        """Record the search settings and the fixed face IDs in search order."""
        versions = inputs.acquisition_versions(objects, cloud_key)
        scans = [source.scan for source in inputs.scans.sources]
        rules = inputs.settings.rules
        values = {"adjustment": solution, "assignments": versions.ownership, "scans": scans, "scan_inputs": cloud_key,
                  "detection": asdict(inputs.settings.detection),
                  "limits": [rules.pick_same_face_mm, rules.pick_angle_mrad, rules.circle_plane_mm, rules.circle_plane_deg]}
        operation = record_operation("measure.find", targets=tuple(versions.faces), values=values)
        key = operation_result_key(operation, {"adjustment": solution, "assignments": versions.ownership},
                                   calculation_version=FIND_CALCULATION_VERSION)
        return cls(operation, versions, solution, key)

    def reusable(self, root, *, retained=False):
        """Read a previous result only if the entire search key still applies."""
        existing = load_face_acquisition(root, self.solution, listing=True, versions=self.versions,
                                         result_key=self.key if retained else None)
        if (existing is not None and existing.result_key == self.key
                and existing.faces.keys() == self.versions.faces.keys()
                and not any(face.stale for face in existing.faces.values())):
            return existing
        return None

    def publish_acquisition(self, root, acquisition, *, explicit):
        """Commit the user action with its result, or save a refit calculation."""
        if not explicit:
            return save_face_acquisition(root, acquisition)
        history = read_operation_history(root)
        targets = (face_acquisition_path(root, self.solution),
                   cached_face_acquisition_path(root, self.solution, self.key))
        with publish_operations(root, history, (self.operation,), targets) as provenance:
            return save_face_acquisition(root, acquisition, inputs=(provenance,))
