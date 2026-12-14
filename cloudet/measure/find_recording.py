"""Identify and preserve the result of a Find operation."""

from dataclasses import asdict, dataclass, replace

from cloudet.data.face_acquisition import (
    AcquisitionVersions, adopt_cached_face_acquisition, face_acquisition_path, load_face_acquisition,
    prepare_acquisition_write, save_face_acquisition,
)
from cloudet.data.files import remove_file
from cloudet.data.object_storage import load_objects
from cloudet.data.operations.operation_controls import effective_actions
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation, read_operation_history
from cloudet.data.operations.operation_results import operation_result_key
from cloudet.data.operations.operation_updates import record_operation
from cloudet.data.operations.project_seed import publish_project_actions
from cloudet.measure.measurement_errors import InvalidMeasurement


FIND_CALCULATION_VERSION = 2
_FIND_ACTION = "measure.find"


def find_result_key(operation):
    """Locate the result of the inputs and settings saved by an explicit Find."""
    values = operation.values
    action = replace(operation, values={name: value for name, value in values.items() if name != "outcome"})
    return operation_result_key(action, {"adjustment": values["adjustment"], "assignments": values["assignments"]},
                                calculation_version=FIND_CALCULATION_VERSION)


def is_find_action(operation):
    """Recognize an explicit acquisition from the operation history."""
    return operation.kind == _FIND_ACTION


def _find_actions(operations, adjustment):
    return tuple(action for action in operations if is_find_action(action) and action.values.get("adjustment") == adjustment)


def _effective_find(history, adjustment):
    actions = _find_actions(effective_actions(history).values(), adjustment)
    return next((action for action in reversed(actions) if not action.suppressed), None)


def timeline_find_key(history, adjustment):
    """Identify the applicable Find or the result saved before the first Find."""
    action = _effective_find(history, adjustment)
    if action is not None:
        return find_result_key(action)
    originals = _find_actions(history.operations, adjustment)
    if originals and "outcome" in originals[0].values:
        return originals[0].values["outcome"].get("previous_result_key")
    seed = next((operation for operation in history.operations if operation.kind == PROJECT_SEED), None)
    return None if seed is None else seed.values["acquisitions"].get(adjustment)


def find_adjustments(history):
    """List the adjustments with an explicit Find in this history."""
    return {action.values["adjustment"] for action in history.operations if is_find_action(action)}


def edited_find_scope(history, adjustment):
    """Keep an edited Find's explicit face selection on subsequent refits."""
    if history is None:
        return None
    originals = _find_actions(history.operations, adjustment)
    if not originals:
        return None
    action = _effective_find(history, adjustment)
    if action is None:
        return ()
    original = next(item for item in originals if item.identity == action.identity)
    return action.targets if action.targets != original.targets else None


def select_find_result(root, adjustment, key):
    """Project a saved search into the acquisition used by ordinary Measure."""
    if key is None:
        remove_file(face_acquisition_path(root, adjustment))
    else:
        adopt_cached_face_acquisition(root, adjustment, key)


def restore_edited_find(root, adjustment):
    """Repair a saved acquisition pointer that predates an edit of this Find."""
    history = read_operation_history(root)
    scope = edited_find_scope(history, adjustment)
    if scope is None:
        return
    key = timeline_find_key(history, adjustment)
    current = load_face_acquisition(root, adjustment, listing=True)
    if current is not None:
        if current.result_key == key:
            return
        if scope:
            objects = load_objects(root)
            expected = set() if objects is None else set(scope) & {face.id for _, face in objects.faces()}
            if current.faces.keys() == expected:
                return
    if key is not None and load_face_acquisition(root, adjustment, listing=True, result_key=key) is None:
        raise InvalidMeasurement("The edited Find result is unavailable. Run Find again.")
    if key is not None or current is not None:
        select_find_result(root, adjustment, key)


@dataclass(frozen=True)
class FindRecording:
    """One search's explicit choices and the inputs that determine its results."""

    operation: Operation
    versions: AcquisitionVersions
    solution: str
    key: str

    @classmethod
    def capture_discovery(cls, solution, objects, inputs, cloud_key, *, pairs=None, prior=None):
        """Record the search settings and the fixed face IDs in search order."""
        versions = inputs.acquisition_versions(objects, cloud_key, pairs=pairs)
        scans = [source.scan for source in inputs.scans.sources]
        rules = inputs.settings.rules
        assignments = inputs.search_ownership(versions.ownership)
        values = {"adjustment": solution, "assignments": assignments, "scans": scans, "scan_inputs": cloud_key,
                  "detection": asdict(inputs.settings.detection),
                  "limits": [rules.pick_same_face_mm, rules.pick_angle_mrad, rules.circle_plane_mm, rules.circle_plane_deg]}
        targets = tuple(versions.faces)
        operation = (record_operation(_FIND_ACTION, targets=targets, values=values) if prior is None else
                     replace(prior, targets=targets, values=values))
        return cls(operation, versions, solution, find_result_key(operation))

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
        previous = load_face_acquisition(root, self.solution, listing=True)
        operation = self.with_outcome(acquisition, None if previous is None else previous.result_key)
        prepared = prepare_acquisition_write(root, acquisition)
        with publish_project_actions(root, (operation,), prepared.paths) as provenance:
            return prepared.store(root, inputs=(provenance,))

    def with_outcome(self, acquisition, previous_key):
        """Retain the number found and the acquisition that preceded this search."""
        outcome = {"previous_result_key": previous_key,
                   "found": sum(bool(face.sources) for face in acquisition.faces.values())}
        return replace(self.operation, values={**self.operation.values, "outcome": outcome})
