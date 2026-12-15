"""Extract earlier Register input evidence from the edits that first read it."""

from dataclasses import replace
from uuid import NAMESPACE_URL, uuid5

from cloudet.data.operations.operation_history import (
    PROJECT_INPUT, REGISTER_INPUT_FIELDS_REQUIRING_CONVERSION, Operation, OperationHistory,
)
from cloudet.data.operations.register_inputs import RegisterInput, recorded_observation_key


def _probe_inputs(values):
    known = {key: {"value": value} for key, value in values.get("input_probe_readings", {}).items()}
    for identity, placement in values.get("input_cone_placements", {}).items():
        fields = {"scan": placement["scan"], "position": placement.get("position") or None,
                  "position_id": placement["position_id"] or None}
        known[identity] = {"partial": True, "value": {"marker": placement["marker"], "reading": fields}}
    return known


def _input_values(action):
    values = action.values
    baseline = {}
    for field, domain in (("input_positions", RegisterInput.POSITIONS), ("input_world_positions", RegisterInput.WORLD)):
        if values.get(field):
            baseline[domain.value] = values[field]
    if probes := _probe_inputs(values):
        baseline[RegisterInput.PROBES.value] = probes
    if "input_choice" in values:
        baseline[RegisterInput.CHOICES.value] = [{"key": recorded_observation_key(action), "choice": values["input_choice"]}]
    return baseline


def convert_register_history(history):
    """Keep edit identities and put earlier input values at their original point."""
    converted = []
    for action in history.operations:
        old_fields = REGISTER_INPUT_FIELDS_REQUIRING_CONVERSION & action.values.keys()
        if action.kind.startswith("register.") and old_fields:
            if values := _input_values(action):
                identity = uuid5(NAMESPACE_URL, f"cloudet:register-input:{action.identity}").hex
                converted.append(Operation(identity, PROJECT_INPUT, action.created, values={"register_inputs": values}))
            action = replace(action, values={key: value for key, value in action.values.items() if key not in old_fields})
        converted.append(action)
    return OperationHistory(tuple(converted))
