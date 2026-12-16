"""Replay confirmed probe measurements without reopening their source files."""

from dataclasses import dataclass
from uuid import uuid4

from cloudet.core.calculation_errors import CalculationRefused
from cloudet.data.formats import MARKERS, REFERENCES
from cloudet.data.markers import markers_from_payload
from cloudet.data.operations.operation_history import PROJECT_SEED, Operation
from cloudet.data.operations.operation_replay import replay_operations
from cloudet.data.operations.register_inputs import (
    RegisterInput, recorded_observation_key, register_input_values,
)
from cloudet.data.record_validation import require_marker_value_types
from cloudet.data.references import reference_reading_payload, references_from_payload, world_payload
from cloudet.register.observation_history import is_observation_decision
from cloudet.register.reference_points import reference_state_from_records


@dataclass(frozen=True)
class _ProbeStep:
    action: Operation
    value: dict | None
    partial: bool = False


def probe_action_values(history, edits):
    """Encode the choices made for each reading and any unrecorded starting values."""
    changes, inputs, order = {}, {}, {}
    identities = [(edit.reading or edit.previous).reading_id or uuid4().hex for edit in edits]
    known = replay_probe_values(history, identities) if history is not None and identities else {}
    for identity, edit in zip(identities, edits):
        before = _reading_value(edit.previous_marker, edit.previous)
        after = _reading_value(edit.marker, edit.reading)
        if identity in changes:
            raise CalculationRefused("More than one probe edit has the same reading identity.")
        if history is None:
            previous = before if edit.previous is None or edit.previous.reading_id else None
        else:
            previous = known.get(identity)
        if before != previous:
            inputs[identity] = {"value": before}
        changes[identity] = after
        if before is not None:
            order[identity] = [edit.previous_point_index, edit.previous_index]
    return {"probe_readings": changes, "prior_probe_order": order}, inputs or None


def _reading_value(name, reading):
    return None if reading is None else {"marker": name, "reading": reference_reading_payload(reading)}


def _seed_references(history):
    seed = next((action for action in history.operations if action.kind == PROJECT_SEED), None) if history else None
    records = seed.values.get("register", {}) if seed else {}
    marker_values = records.get(MARKERS.name)
    reference_values = records.get(REFERENCES.name)
    markers = None
    if marker_values is not None:
        require_marker_value_types(marker_values)
        markers = markers_from_payload("Starting observations", marker_values)
    references = references_from_payload(reference_values) if reference_values is not None else None
    return reference_state_from_records(markers, references).references


def _reading_values(references):
    return {reading.reading_id: _reading_value(point.name, reading)
            for point in references.points for reading in point.observations if reading.reading_id}


def _probe_step(action, identity):
    if identity in action.values.get("probe_readings", ()):
        return _ProbeStep(action, action.values["probe_readings"][identity])
    if identity in action.values.get("cone_placements", ()):
        return _ProbeStep(action, _placement_patch(action.values["cone_placements"][identity]), partial=True)
    supplied = register_input_values(action, RegisterInput.PROBES) or {}
    if identity in supplied:
        values = supplied[identity]
        return _ProbeStep(action, values["value"], partial=values.get("partial", False))
    for entry in register_input_values(action, RegisterInput.CHOICES) or ():
        key = entry["key"]
        if key[0] == "cone" and key[-1] == identity:
            return _ProbeStep(action, _choice_patch(key[2], entry["choice"]), partial=True)
    if is_observation_decision(action):
        key = recorded_observation_key(action)
        if key[0] == "cone" and key[-1] == identity:
            return _ProbeStep(action, _choice_patch(key[2], action.values), partial=True)
    return None


def _placement_patch(placement):
    return {"marker": placement["marker"], "reading": {"scan": placement["scan"],
            "position": placement.get("position") or None, "position_id": placement["position_id"] or None}}


def _choice_patch(name, choice):
    return {"marker": name, "reading": {"use": None if choice["use"] else False, "note": choice["note"] or None}}


def _apply_probe_value(current, value, partial):
    if not partial:
        return value
    reading = {**(current["reading"] if current is not None else {}), **value["reading"]}
    return {"marker": value["marker"], "reading": {key: item for key, item in reading.items() if item is not None}}


def _replay_probe(history, identity, baseline):
    # Field-only actions leave the coordinates and uncertainty already in the projection intact.
    steps = [step for action in history.operations if (step := _probe_step(action, identity)) is not None]
    commands = {step.action.identity: step for step in steps}
    relevant = history.for_replay(lambda action: action.identity in commands)

    def apply_probe(current, action):
        step = commands[action.identity]
        return _apply_probe_value(current, step.value, step.partial)

    return replay_operations(baseline, relevant, dict.fromkeys((step.action.kind for step in steps), apply_probe)).state


def replay_probe_values(history, identities):
    """Read the verified fields of each probe after imports, moves and observation decisions."""
    seed = _reading_values(_seed_references(history))
    return {identity: _replay_probe(history, identity, seed.get(identity)) for identity in identities}


def _replay_world_position(history, identity, baseline):
    domain = RegisterInput.WORLD
    edits = [action for action in history.operations if identity in action.values.get(domain.value, ())
             or identity in (register_input_values(action, domain) or ())]
    included = {action.identity for action in edits}
    relevant = history.for_replay(lambda action: action.identity in included)

    def apply_value(_previous, action):
        supplied = register_input_values(action, domain)
        return (supplied if supplied is not None else action.values[domain.value])[identity]

    return replay_operations(baseline, relevant, dict.fromkeys((action.kind for action in edits), apply_value)).state


def _world_values(references):
    return {point.name: world_payload(point.world) for point in references.points if point.world is not None}


def world_action_values(history, before, after):
    """Record changed world positions and the earlier values missing from the history."""
    current, accepted = _world_values(before), _world_values(after)
    seed = current if history is None or current == accepted else _world_values(_seed_references(history))
    changes, inputs = {}, {}
    for name in sorted(current.keys() | accepted.keys()):
        previous, updated = current.get(name), accepted.get(name)
        if previous == updated:
            continue
        recorded = seed.get(name) if history is None else _replay_world_position(history, name, seed.get(name))
        if recorded != previous:
            inputs[name] = previous
        changes[name] = updated
    return {"world_positions": changes}, inputs or None
