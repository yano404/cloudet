"""Select the saved discovery result applicable to an operation history."""

from dataclasses import dataclass, replace

from cloudet.data.files import json_digest
from cloudet.data.operations.operation_history import FIND_ACTION, PROJECT_SEED, is_acquisition_input
from cloudet.data.operations.operation_results import operation_result_key
from cloudet.data.survey.point_inputs import find_point_receipt


FIND_CALCULATION_VERSION = 2
FIND_LABEL = "Find faces from photogrammetry"
FIND_SELECTION_CHANGED = "the faces chosen for Find changed"
FIND_POINTS_UNRECORDED = "Find source cloud versions were not recorded"
_LIMIT_TARGETS = "limit_to_targets"


@dataclass(frozen=True)
class DerivedFindSelection:
    """The effective Find targets for an adjustment with no Find of its own."""

    targets: tuple[str, ...] | None
    version: str
    prior_result_key: str | None

    def matches(self, version, result_key):
        """Use an acquisition built for this selection or its recorded starting state."""
        return version == self.version or (self.prior_result_key is not None and result_key == self.prior_result_key)


def find_result_key(operation):
    """Locate the result of the inputs and settings saved by an explicit Find."""
    return find_calculation_key(operation.targets, operation.values, creates=operation.creates)


def find_calculation_key(targets, values, *, creates=()):
    """Identify the search by its targets, settings and input versions."""
    inputs = {"adjustment": values["adjustment"], "assignments": values["assignments"]}
    parameters = {key: value for key, value in values.items() if key != _LIMIT_TARGETS}
    return operation_result_key(FIND_ACTION, parameters, inputs, calculation_version=FIND_CALCULATION_VERSION,
                                targets=targets, creates=creates)


def is_find_action(operation):
    """Recognize an explicit acquisition from the operation history."""
    return operation.kind == FIND_ACTION


def _find_actions(operations, adjustment):
    return tuple(action for action in operations if is_find_action(action) and action.values.get("adjustment") == adjustment)


def find_action_at(history, adjustment):
    """Return the latest applicable Find for this adjustment and history prefix."""
    return history.latest_action(lambda action: is_find_action(action) and action.values.get("adjustment") == adjustment)


def find_inputs_at(history, adjustment):
    """Get the active Find's verified receipt before using its source points."""
    action = find_action_at(history, adjustment)
    return None if action is None else find_point_receipt(action.values)


def unrecorded_find_key(history, adjustment):
    """Identify a selected saved Find whose points cannot be reused for a fit."""
    if history is None:
        return None
    action = find_action_at(history, adjustment)
    if action is not None and find_point_receipt(action.values, allow_unrecorded=True) is None:
        return find_result_key(action)
    return None


def automatic_find_block(history, adjustment, result_key):
    """Explain when an actual acquisition key cannot be used for automatic Measure."""
    if result_key is not None and result_key == unrecorded_find_key(history, adjustment):
        return FIND_POINTS_UNRECORDED
    return ""


def timeline_find_key(history, adjustment):
    """Identify the applicable Find or the result saved before the first Find."""
    action = find_action_at(history, adjustment)
    if action is not None:
        return find_result_key(action)
    return starting_find_key(history, adjustment)


def starting_find_key(history, adjustment):
    """Find the acquisition superseded by the first explicit search in this state."""
    originals = _find_actions(history.operations, adjustment)
    recorded_key = _seed_acquisition_key(history, adjustment)
    for operation in history.operations:
        if originals and operation.identity == originals[0].identity:
            break
        if is_acquisition_input(operation) and adjustment in operation.values["acquisitions"]:
            recorded_key = operation.values["acquisitions"][adjustment]
    return recorded_key


def _seed_acquisition_key(history, adjustment):
    seed = next((operation for operation in history.operations if operation.kind == PROJECT_SEED), None)
    return None if seed is None else seed.values.get("acquisitions", {}).get(adjustment)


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
    action = find_action_at(history, adjustment)
    if action is None:
        return ()
    return _explicit_targets(action)


def pin_revised_find_scope(original, revised):
    """Keep the operator's explicit selection on future refits."""
    if _LIMIT_TARGETS in revised.values:
        return revised
    if original.targets == revised.targets and not original.values.get(_LIMIT_TARGETS):
        return revised
    return replace(revised, values={**revised.values, _LIMIT_TARGETS: True})


def _explicit_targets(action):
    return action.targets if action.values.get(_LIMIT_TARGETS) else None


def derived_find_selection(history, adjustment, *, previously_derived=False):
    """Follow explicit Find revisions across automatically reacquired adjustments."""
    if history is None:
        return None
    effective = tuple(operation for operation in history.operations
                      if is_find_action(operation) and not operation.suppressed)
    if _find_actions(effective, adjustment):
        return None
    current = effective[-1] if effective else None
    if current is None and not previously_derived:
        return None
    prior_result = starting_find_key(history, adjustment) if current is None else None
    identity = None if current is None else current.identity
    targets = () if current is None else _explicit_targets(current)
    recorded_targets = () if current is None else current.targets
    version = json_digest({"find": identity, "targets": recorded_targets, "prior_result": prior_result})
    return DerivedFindSelection(targets, version, prior_result)
