"""Select the saved discovery result applicable to an operation history."""

from dataclasses import dataclass

from cloudet.data.files import json_digest
from cloudet.data.operations.operation_controls import effective_actions
from cloudet.data.operations.operation_history import PROJECT_SEED, is_acquisition_input
from cloudet.data.operations.operation_results import operation_result_key


FIND_CALCULATION_VERSION = 2
FIND_ACTION = "measure.find"
FIND_LABEL = "Find faces from photogrammetry"
FIND_SELECTION_CHANGED = "the faces chosen for Find changed"


@dataclass(frozen=True)
class DerivedFindSelection:
    """The effective Find targets for an adjustment with no Find of its own."""

    targets: tuple[str, ...]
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
    return operation_result_key(FIND_ACTION, values, inputs, calculation_version=FIND_CALCULATION_VERSION,
                                targets=targets, creates=creates)


def is_find_action(operation):
    """Recognize an explicit acquisition from the operation history."""
    return operation.kind == FIND_ACTION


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
    return starting_find_key(history, adjustment)


def starting_find_key(history, adjustment):
    """Find the acquisition superseded by the first explicit search in this state."""
    originals = _find_actions(history.operations, adjustment)
    if originals:
        for operation in history.operations:
            if is_acquisition_input(operation) and operation.targets == (originals[0].identity,):
                return operation.values["acquisitions"][adjustment]
    return _seed_acquisition_key(history, adjustment)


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
    action = _effective_find(history, adjustment)
    if action is None:
        return ()
    original = next(item for item in originals if item.identity == action.identity)
    return action.targets if action.targets != original.targets else None


def derived_find_selection(history, adjustment):
    """Follow explicit Find revisions across automatically reacquired adjustments."""
    if history is None:
        return None
    effective = tuple(operation for operation in effective_actions(history).values()
                      if is_find_action(operation) and not operation.suppressed)
    if _find_actions(effective, adjustment):
        return None
    originals = [operation for operation in history.operations
                 if is_find_action(operation) and operation.values.get("adjustment") != adjustment]
    if not originals:
        return None
    current = effective[-1] if effective else None
    latest = originals[-1]
    if current is not None and current.identity == latest.identity and current.targets == latest.targets:
        return None
    prior_result = _seed_acquisition_key(history, adjustment) if current is None else None
    targets = () if current is None else current.targets
    identity = None if current is None else current.identity
    version = json_digest({"find": identity, "targets": targets, "prior_result": prior_result})
    return DerivedFindSelection(targets, version, prior_result)
