"""Identify and preserve the result of a Find operation."""

from dataclasses import asdict, dataclass, replace

from cloudet.data.face_acquisition import (
    adopt_cached_face_acquisition, face_acquisition_path, load_face_acquisition,
    prepare_acquisition_write, save_face_acquisition,
)
from cloudet.data.files import remove_file
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.find_history import (
    automatic_find_block, derived_find_selection, edited_find_scope, find_adjustments, find_calculation_key,
    starting_find_key, timeline_find_key,
)
from cloudet.data.operations.operation_history import FIND_ACTION, PROJECT_INPUT, read_operation_history
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.measure.acquisition_inputs import AcquisitionVersions, load_current_acquisition
from cloudet.data.survey.measurement_errors import InvalidMeasurement


def select_find_result(root, adjustment, key):
    """Project a saved search into the acquisition used by ordinary Measure."""
    if key is None:
        remove_file(face_acquisition_path(root, adjustment))
    else:
        adopt_cached_face_acquisition(root, adjustment, key)


def restore_edited_find(root, adjustment) -> bool:
    """Repair a pointer that predates a Find edit and report whether it changed."""
    history = read_operation_history(root)
    scope = edited_find_scope(history, adjustment)
    if scope is None:
        derived = derived_find_selection(history, adjustment)
        if derived is not None and derived.prior_result_key is not None:
            return _restore_prior_find(root, adjustment, derived.prior_result_key)
        return False
    key = timeline_find_key(history, adjustment)
    if automatic_find_block(history, adjustment, key):
        return False
    current = load_face_acquisition(root, adjustment, listing=True)
    if current is not None:
        if current.result_key == key:
            return False
        if scope:
            objects = load_objects(root)
            expected = set() if objects is None else set(scope) & {face.id for _, face in objects.faces()}
            if current.faces.keys() == expected:
                return False
    if key is not None and load_face_acquisition(root, adjustment, listing=True, result_key=key) is None:
        raise InvalidMeasurement("The edited Find result is unavailable. Run Find again.")
    if key is not None or current is not None:
        select_find_result(root, adjustment, key)
        return True
    return False


def _restore_prior_find(root, adjustment, key):
    current = load_face_acquisition(root, adjustment, listing=True)
    if current is not None and current.result_key == key:
        return False
    if load_face_acquisition(root, adjustment, listing=True, result_key=key) is not None:
        select_find_result(root, adjustment, key)
        return True
    return False


@dataclass(frozen=True)
class FindCalculation:
    """One search's explicit choices and the inputs that determine its results."""

    values: dict
    versions: AcquisitionVersions
    solution: str
    key: str

    @classmethod
    def capture_discovery(cls, solution, inputs, versions, *, compute_backend, derived_version=None, creates=()):
        """Capture the search settings and fixed face IDs in search order."""
        scans = [source.scan for source in inputs.scans.sources]
        rules = inputs.settings.rules
        assignments = inputs.search_ownership(versions.ownership)
        values = {"adjustment": solution, "assignments": assignments, "scans": scans, "scan_inputs": versions.scan_inputs,
                  "detection": {**asdict(inputs.settings.detection), "compute_backend": compute_backend},
                  "limits": [rules.pick_same_face_mm, rules.pick_angle_mrad, rules.circle_plane_mm, rules.circle_plane_deg]}
        if derived_version is not None:
            values["derived_find_version"] = derived_version
        key = find_calculation_key(versions.faces, values, creates=creates)
        return cls(values, versions, solution, key)

    def reusable(self, root, *, retained=False):
        """Read a previous result only if the entire search key still applies."""
        existing = load_current_acquisition(root, self.solution, self.versions, listing=True,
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
        operation = self.as_find_operation()
        prefix = self._starting_acquisition(root, operation)
        prepared = prepare_acquisition_write(root, acquisition)
        with publish_project_actions(root, (*prefix, operation), prepared.publication_paths()) as provenance:
            return prepared.store(root, inputs=(provenance,))

    def _starting_acquisition(self, root, operation):
        """Record a baseline that changed between the project seed and its first Find."""
        history = read_operation_history(root)
        if history is None or self.solution in find_adjustments(history):
            return ()
        previous = load_face_acquisition(root, self.solution, listing=True)
        previous_key = None if previous is None else previous.result_key
        if previous_key == starting_find_key(history, self.solution):
            return ()
        values = {"acquisitions": {self.solution: previous_key}}
        return (record_operation(PROJECT_INPUT, targets=(operation.identity,), values=values),)

    def as_find_operation(self, prior=None):
        """Record the inputs of this search, retaining an edited Find's identity."""
        targets = tuple(self.versions.faces)
        if prior is None:
            return record_operation(FIND_ACTION, targets=targets, values=self.values)
        return replace(prior, targets=targets, values=self.values)
