"""Separate earlier Find inputs from their recorded acquisition results."""

from dataclasses import replace
from uuid import NAMESPACE_URL, uuid5

from cloudet.data.face_acquisition import RESULT_KEY, saved_acquired_face_count
from cloudet.data.operations.find_history import find_result_key, is_find_action, starting_find_key
from cloudet.data.operations.operation_controls import EDIT_OPERATION
from cloudet.data.operations.operation_history import Operation, OperationHistory, PROJECT_INPUT, is_acquisition_input


def convert_find_results(root, history):
    """Retain the recorded first acquisition, action identities and search results."""
    searches = {action.identity: action for action in history.operations if is_find_action(action)}
    recorded_inputs = {action.targets for action in history.operations if is_acquisition_input(action)}
    converted = []
    seen_adjustments = set()
    for action in history.operations:
        if is_find_action(action):
            adjustment = action.values["adjustment"]
            if "outcome" in action.values:
                action, previous = _convert_find_outcome(root, action)
                if adjustment not in seen_adjustments and previous != starting_find_key(history, adjustment):
                    if (action.identity,) in recorded_inputs:
                        raise ValueError(f"Find {action.identity} has conflicting earlier acquisition keys.")
                    converted.append(_acquisition_input(action, previous))
            seen_adjustments.add(adjustment)
        elif action.kind == EDIT_OPERATION and "outcome" in action.values["values"]:
            action = _convert_find_edit(root, action, searches)
        converted.append(action)
    return OperationHistory(tuple(converted))


def _convert_find_edit(root, edit, searches):
    original = searches.get(edit.targets[0])
    if original is None:
        raise ValueError(f"Find edit {edit.identity} refers to an unknown search.")
    replacement = replace(original, targets=edit.values["targets"], values=edit.values["values"])
    converted, _ = _convert_find_outcome(root, replacement)
    return replace(edit, values={**edit.values, "values": converted.values})


def _convert_find_outcome(root, action):
    values = dict(action.values)
    outcome = values.pop("outcome")
    if not isinstance(outcome, dict) or type(outcome.get("found")) is not int or outcome["found"] < 0:
        raise ValueError(f"Find {action.identity} has an unreadable result count.")
    previous = outcome.get("previous_result_key")
    if previous is not None and (not isinstance(previous, str) or not RESULT_KEY.fullmatch(previous)):
        raise ValueError(f"Find {action.identity} has an invalid earlier acquisition key.")
    converted = replace(action, values=values)
    found = saved_acquired_face_count(root, values["adjustment"], find_result_key(converted))
    if found != outcome["found"]:
        raise ValueError(f"The saved acquisition for Find {action.identity} cannot verify its result count.")
    return converted, previous


def _acquisition_input(action, previous):
    identity = uuid5(NAMESPACE_URL, f"cloudet:acquisition-input:{action.identity}").hex
    return Operation(identity, PROJECT_INPUT, action.created, targets=(action.identity,),
                     values={"acquisitions": {action.values["adjustment"]: previous}})
